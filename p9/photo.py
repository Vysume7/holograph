"""P9: photos and scans of real paper, with every part adjustable.

A scene (random_scene(rng) or chosen by hand) says:
  stock       the physical sheet: print (A4) / spiral (holes and a wire coil) / exercise (a coloured
              cover under the page) / notebook (torn-out edge) / scratch (thin rough paper, the
              back shows through) / legal (the gummed top strip of a pad)
  deform      flat / curl / crease / wrinkle / corner (a lifted corner)
  background  wood / white_desk / cloth / book (on a book) / stack (on other sheets)
  light       daylight / lamp / shadow (of a hand or phone) / flash
  camera      tilt (perspective), distortion (barrel), blur, noise, jpeg quality
Ink: colour by name (INKS) and the pen kind of p1.page.Pen: pencil gets graphite grain and a
grey colour, fountain ink feathers, ballpoint has a slight sheen; the back of the sheet shows
through (another page's ink mirrored).

Looks:
  photo(alpha, spec, seed, ink, kind, scene, back)    a phone photo on a desk
  scan(alpha, spec, seed, ink, kind, back)            a flatbed scan
  scanapp(alpha, spec, seed, ink, kind, mode, back)   a scanning app (扫描全能王 style): photo,
                                                      corners found and flattened, lit evenly,
                                                      mode "color" / "gray" / "bw"
  python -m p9.photo --demo runs/p9/photo_demo      # every option on one test page
"""
import argparse
import os

import cv2
import numpy as np

INKS = {"black": (24, 24, 30), "gel": (22, 24, 40), "blue": (28, 52, 140), "darkblue": (30, 44, 110),
        "red": (176, 30, 36), "green": (20, 100, 60), "graphite": (72, 72, 78)}
STOCKS = ("print", "spiral", "exercise", "notebook", "scratch", "legal")
DEFORMS = ("flat", "curl", "crease", "wrinkle", "corner")
BACKGROUNDS = ("wood", "white_desk", "cloth", "book", "stack")
LIGHTS = ("daylight", "lamp", "shadow", "flash", "classroom", "warm_desk")


def ink_rgb(ink, spec=None, kind="gel", default="gel"):
    if isinstance(ink, (tuple, list, np.ndarray)):
        return np.array(ink, np.float32)
    if ink in (None, "auto"):
        if spec and spec.get("ink"):
            return np.array(spec["ink"], np.float32)
        if kind == "pencil":
            return np.array(INKS["graphite"], np.float32)
        ink = default
        if not isinstance(ink, str):
            return np.array(ink, np.float32)
    return np.array(INKS.get(ink, INKS["gel"]), np.float32)


def pics_layer(H, W, pics):
    """pasted pictures: (RGB float, coverage) at page px"""
    if not pics:
        return None
    from PIL import Image
    rgb = np.zeros((H, W, 3), np.float32)
    m = np.zeros((H, W), np.float32)
    for f, (x0, y0, x1, y1) in pics:
        im = Image.open(f).convert("RGB")
        x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
        x1, y1 = min(x1, W), min(y1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        rgb[y0:y1, x0:x1] = np.asarray(im.resize((x1 - x0, y1 - y0), Image.LANCZOS), np.float32)
        m[y0:y1, x0:x1] = 1.0
    return rgb, m


def random_scene(rng, stock=None):
    return {"stock": stock or "print",
            "deform": DEFORMS[rng.choice(len(DEFORMS), p=[0.25, 0.3, 0.15, 0.15, 0.15])],
            "background": BACKGROUNDS[rng.integers(len(BACKGROUNDS))],
            "light": LIGHTS[rng.choice(len(LIGHTS), p=[0.30, 0.22, 0.20, 0.08, 0.10, 0.10])],
            "tilt": float(rng.uniform(0.3, 1.0)), "distortion": float(rng.uniform(0, 1)),
            "blur": float(rng.uniform(0.2, 1.0)), "noise": float(rng.uniform(0.3, 1.0)),
            "jpeg": int(rng.integers(72, 92)), "fill": float(rng.uniform(0.85, 0.95))}


# ------------------------------------------------------------------ fields

def smooth_noise(shape, cell, rng):
    """smooth random field ~N(0,1) with features about `cell` px across"""
    H, W = shape
    small = rng.normal(0, 1, (max(2, int(H / cell) + 3), max(2, int(W / cell) + 3))).astype(np.float32)
    f = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    return f / (f.std() + 1e-6)


def _fibre(H, W, rng, strength):
    low = smooth_noise((H, W), 64, rng)
    fine = rng.normal(0, 1, (H, W)).astype(np.float32)
    fib = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=5.0, sigmaY=0.7)
    return strength * (0.9 * low + 0.6 * fine + 1.2 * fib / (fib.std() + 1e-6))


def _paper_base(spec, H, W):
    from p1.page import PAPER, draw_paper
    col = np.array(spec.get("color", PAPER) if spec else PAPER, np.float32)
    paper = np.broadcast_to(col, (H, W, 3)).astype(np.uint8).copy()
    if spec:
        paper = draw_paper(paper, spec, np.ones((H, W), np.float32))
    return paper.astype(np.float32)


# ------------------------------------------------------------------ the sheet

def ink_layer(alpha, rng, kind, bleed=0.8):
    """ink coverage 0..1 as it sits in real paper"""
    a = alpha.astype(np.float32) / 255.0
    if kind == "pencil":
        # graphite catches only the tops of the paper's tooth
        tooth = cv2.GaussianBlur(rng.normal(0, 1, a.shape).astype(np.float32), (0, 0), 0.8)
        tooth = np.clip(0.8 + 0.45 * tooth / (tooth.std() + 1e-6), 0.2, 1.0)
        return np.clip(cv2.GaussianBlur(a, (0, 0), 0.5) * 1.25 * tooth, 0, 1)
    a = cv2.GaussianBlur(a, (0, 0), bleed * (1.5 if kind == "fountain" else 1.0))
    a = np.clip(a * (1.3 if kind == "fountain" else 1.22), 0, 1)
    dens = cv2.resize(rng.uniform(0.82, 1.0, (a.shape[0] // 24 + 2, a.shape[1] // 24 + 2)).astype(np.float32),
                      (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC)
    grain = 1 - 0.10 * np.clip(rng.normal(0, 1, a.shape).astype(np.float32), 0, 3)
    fibre = cv2.GaussianBlur(rng.normal(0, 1, a.shape).astype(np.float32), (0, 0), sigmaX=4.0, sigmaY=0.8)
    absorb = np.clip(1.0 + 0.06 * fibre / (fibre.std() + 1e-6), 0.88, 1.10)
    return np.clip(a * dens * grain * absorb, 0, 1)


def sheet(alpha, spec, rng, ink="gel", kind="gel", stock="print", back=None, fibre=1.4, pics=None):
    """the written sheet as a float RGB image (page px), before any camera; back: another page's
    alpha that shows through from the other side"""
    H, W = alpha.shape
    paper = _paper_base(spec, H, W) * 0.975
    pl = pics_layer(H, W, pics)
    if pl is not None:                                      # printed onto the sheet
        paper = paper * (1 - pl[1][..., None]) + paper * pl[0] / 255.0 * pl[1][..., None]
    thin = {"scratch": 2.0, "notebook": 1.2}.get(stock, 1.0)
    paper += _fibre(H, W, rng, fibre * thin)[..., None]
    if stock == "scratch":                                  # recycled: specks
        sp = (rng.random((H, W)) < 2e-4).astype(np.float32)
        paper -= 40 * cv2.GaussianBlur(sp, (0, 0), 1.2)[..., None] * 6
    if back is not None:
        b = cv2.GaussianBlur(back[:, ::-1].astype(np.float32) / 255.0, (0, 0), 2.2)
        show = (0.05 if stock != "scratch" else 0.13) * rng.uniform(0.7, 1.2)
        paper *= (1 - show * b)[..., None]
    if stock == "legal":                                    # the gummed strip at the top of a pad
        mm = W / 210.0
        paper[: int(9 * mm)] = np.array([128, 36, 40], np.float32) + rng.normal(0, 3, (int(9 * mm), W, 1))
    a = ink_layer(alpha, rng, kind)[..., None]
    col = ink_rgb(ink, spec, kind)
    dens = 0.94 if kind != "pencil" else 0.85
    out = paper * (1 - dens * a) + col * dens * a
    if kind == "ballpoint":                                 # a faint sheen where the paste is thick
        out += 10 * (a > 0.85) * cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.0)[..., None].clip(0, 2)
    return out


def sheet_mask(H, W, stock, rng):
    """1 where the sheet is (spiral: punched holes; notebook: torn edge)"""
    m = np.ones((H, W), np.float32)
    mm = W / 210.0
    holes = []
    if stock == "spiral":
        y = 9 * mm
        while y < H - 6 * mm:
            holes.append((int(5.5 * mm), int(y)))
            cv2.ellipse(m, (int(5.5 * mm), int(y)), (int(1.6 * mm), int(2.4 * mm)), 0, 0, 360, 0, -1, cv2.LINE_AA)
            y += 8.47 * mm
    if stock == "notebook":                                 # torn along the perforation
        prof = np.cumsum(rng.normal(0, 0.35, H)) * 0.15 + rng.normal(0, 0.5, H)
        prof = 1.2 * mm + np.convolve(prof - prof.mean(), np.ones(5) / 5, "same")
        xx = np.arange(W)[None]
        m *= (xx > prof[:, None]).astype(np.float32)
    return m, holes


# ------------------------------------------------------------------ deformation (a height field)

def height_field(H, W, deform, rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / W, yy / H
    if deform == "curl":
        side = rng.integers(2)
        h = (u if side else 1 - u) ** 2.2 * rng.uniform(0.02, 0.05) * W + np.sin(np.pi * u) * 0.006 * W
    elif deform == "crease":                                # folded in half or in thirds, then opened
        h = np.zeros((H, W), np.float32)
        for c in ([0.5] if rng.random() < 0.6 else [1 / 3, 2 / 3]):
            ang = rng.uniform(-0.03, 0.03)
            d = (v - c - ang * (u - 0.5)) * H
            h += -np.abs(d) * rng.uniform(0.006, 0.012) + 0.0
            h -= 1.5 * np.exp(-(d / 2.5) ** 2)                    # the fold itself: a thin groove
        h -= h.min()
    elif deform == "wrinkle":
        # crumpled and flattened again: many straight folds, each a shallow valley or ridge, so the
        # sheet is a patchwork of nearly flat facets with sharp edges between them
        h = smooth_noise((H, W), W / 2, rng) * 0.003 * W
        for _ in range(int(rng.integers(10, 22))):
            th = rng.uniform(0, np.pi)
            c = rng.uniform(0.1, 0.9, 2)
            d = ((u - c[0]) * np.cos(th) + (v - c[1]) * np.sin(th)) * W
            reach = rng.uniform(0.15, 0.6) * W                         # folds fade out along their length
            along = ((u - c[0]) * -np.sin(th) + (v - c[1]) * np.cos(th)) * W
            fade = np.exp(-(along / reach) ** 2)
            h += rng.choice([-1, 1]) * rng.uniform(0.004, 0.012) * np.abs(d) * fade
    elif deform == "corner":
        cu, cv = (1 - u, 1 - v) if rng.random() < 0.6 else (u, 1 - v)
        t = np.clip(1.25 - cu - cv, 0, None)
        h = t ** 2 * rng.uniform(0.10, 0.18) * W
    else:
        h = smooth_noise((H, W), W / 2, rng) * 0.0015 * W
    return h.astype(np.float32)


def apply_height(img, mask, h, rng, light_dir=None):
    """paper in relief: points move with height (a camera above at an angle) and are shaded by the
    slope towards the light"""
    H, W = h.shape
    hx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=5) / 32.0
    hy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=5) / 32.0
    lx, ly = light_dir if light_dir is not None else rng.uniform(-1, 1, 2)
    shade = 1 + 1.4 * np.clip(-(hx * lx + hy * ly), -0.12, 0.12)
    shade = cv2.GaussianBlur(shade, (0, 0), 1.5)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    mx, my = xx + 0.15 * h, yy + 0.35 * h           # seen from a little below and to the side
    img = cv2.remap(img * shade[..., None], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.remap(mask, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img, mask


# ------------------------------------------------------------------ backgrounds

# real surfaces (Poly Haven, CC0; downloaded with the user's permission 2026-11-26): name -> real width mm
TEXTURES = {
    "wood": {"wood_table_001": 1500, "wood_table": 1000, "wood_table_worn": 550, "wood_table_large": 1550,
             "stained_pine": 900, "oak_veneer_01": 1830, "walnut_veneer": 1800, "plywood": 500,
             "laminate_floor_02": 1700},
    "white_desk": {"white_maple_veneer": 1000, "leather_white": 300},
    "cloth": {"denim_fabric_03": 271, "gingham_check": 284, "hessian_230": 269, "jersey_melange": 291},
}
TEX_DIR = os.environ.get("FN_TEXTURES", "data/p9/textures")
_TEX = {}


def _texture(name):
    if name not in _TEX:
        im = cv2.imread(os.path.join(TEX_DIR, name + ".jpg"), cv2.IMREAD_COLOR)
        if im is None:
            return None
        im = im[..., ::-1].copy()
        if name == "leather_white":                        # its albedo is grey-green: a plain light grey desk
            g = im.astype(np.float32).mean(2, keepdims=True)
            im = np.clip((g - g.mean()) * 1.4 + np.array([224, 224, 220], np.float32), 0, 255).astype(np.uint8)
        _TEX[name] = im
    return _TEX[name]


def have_textures():
    return all(os.path.exists(os.path.join(TEX_DIR, n + ".jpg")) for g in TEXTURES.values() for n in g)


def surface(kind, PH, PW, px_mm, rng):
    """a real surface texture over a plane canvas (PH, PW) at px_mm plane px per mm: tiled at its
    real size (at most 600 mm per tile, so the grain stays sharp), turned, tinted a little"""
    name = list(TEXTURES[kind])[rng.integers(len(TEXTURES[kind]))]
    tex = _texture(name)
    if tex is None:
        return None
    th, tw = tex.shape[:2]
    t_mm = tw / min(TEXTURES[kind][name], 600.0)           # texture px per mm
    ang = rng.choice([0, np.pi / 2, np.pi, 1.5 * np.pi]) + rng.uniform(-0.15, 0.15)
    yy, xx = np.mgrid[0:PH, 0:PW].astype(np.float32)
    X, Y = xx / px_mm, yy / px_mm                          # mm
    ca, sa = np.cos(ang), np.sin(ang)
    u = (ca * X - sa * Y) * t_mm + rng.uniform(0, tw)
    v = (sa * X + ca * Y) * t_mm + rng.uniform(0, th)
    out = cv2.remap(tex, np.mod(u, tw - 1).astype(np.float32), np.mod(v, th - 1).astype(np.float32),
                    cv2.INTER_LINEAR).astype(np.float32)
    out *= rng.uniform(0.94, 1.06) * (1 + rng.uniform(-0.03, 0.03, 3)).astype(np.float32)
    return out


def _book_edge(img, x0, y0, x1, y1, px_mm, rng):
    """the page block of a closed book seen at its bottom / right edge: thin cream lines"""
    t = int(rng.uniform(3, 7) * px_mm)
    col = np.array([236, 230, 214], np.float32)
    strip = col * (1 + 0.05 * np.sin(np.arange(t) * 2.7)[:, None] + 0.02 * rng.normal(0, 1, (t, 1)))
    if 0 <= y1 < img.shape[0] - t:
        img[y1:y1 + t, max(x0, 0):max(min(x1 + t, img.shape[1]), 0)] = strip[:, None, :].astype(np.float32)
    sx = np.array([236, 230, 214], np.float32) * (1 + 0.05 * np.sin(np.arange(t) * 2.3)[None, :, None])
    if 0 <= x1 < img.shape[1] - t:
        img[max(y0, 0):max(min(y1 + t, img.shape[0]), 0), x1:x1 + t] = sx


def plane_background(kind, M, OW, OH, W, H, rng, k=0.5, pad=0.32):
    """the desk (and what lies on it) drawn on the desk plane, then seen through the same
    perspective as the sheet; None when the textures are not there"""
    if not have_textures():
        return None
    PW, PH = int(W * (1 + 2 * pad) * k), int(H * (1 + 2 * pad) * k)
    px_mm = k * W / 210.0
    base = kind if kind in TEXTURES else ("wood" if rng.random() < 0.65 else "white_desk")
    img = surface(base, PH, PW, px_mm, rng)
    sx0, sy0 = int(pad * W * k), int(pad * H * k)         # the sheet on the plane
    sx1, sy1 = sx0 + int(W * k), sy0 + int(H * k)
    if kind == "book":
        mm = px_mm
        x0, y0 = sx0 - int(rng.uniform(4, 22) * mm), sy0 - int(rng.uniform(4, 20) * mm)
        x1, y1 = sx1 + int(rng.uniform(4, 30) * mm), sy1 + int(rng.uniform(4, 25) * mm)
        m = np.zeros((PH, PW), np.float32)
        cv2.rectangle(m, (x0, y0), (x1, y1), 1.0, -1)
        sh = cv2.GaussianBlur(np.roll(np.roll(m, int(4 * mm), 0), int(3 * mm), 1), (0, 0), 4 * mm)
        img *= (1 - 0.45 * sh)[..., None]
        if rng.random() < 0.5:
            cov = surface("cloth", PH, PW, px_mm, rng) * np.array(
                [(0.55, 0.65, 0.95), (1.0, 0.6, 0.55), (0.7, 0.9, 0.7)][rng.integers(3)], np.float32)
        else:
            cov = np.array([(40, 70, 120), (150, 40, 40), (40, 100, 70), (220, 200, 150), (30, 30, 34)][rng.integers(5)],
                           np.float32) * (1 + 0.03 * smooth_noise((PH, PW), 60, rng))[..., None]
        img = img * (1 - m[..., None]) + cov * m[..., None]
        _book_edge(img, x0, y0, x1, y1, px_mm, rng)
    elif kind == "stack":
        for _ in range(int(rng.integers(1, 3))):
            m = np.zeros((PH, PW), np.float32)
            c = ((sx0 + sx1) / 2 + rng.uniform(-25, 25) * px_mm, (sy0 + sy1) / 2 + rng.uniform(-20, 20) * px_mm)
            box = cv2.boxPoints((c, (sx1 - sx0, sy1 - sy0), rng.uniform(-7, 7)))
            cv2.fillConvexPoly(m, box.astype(np.int32), 1.0, cv2.LINE_AA)
            sh = cv2.GaussianBlur(np.roll(np.roll(m, int(1.5 * px_mm), 0), int(1.2 * px_mm), 1), (0, 0), 2.5 * px_mm)
            img *= (1 - 0.35 * sh)[..., None]
            pc = np.array([247, 246, 241], np.float32) * rng.uniform(0.93, 1.0)
            sheet_tex = pc * (1 + 0.012 * rng.normal(0, 1, (PH, PW, 1)).astype(np.float32))
            if rng.random() < 0.6:                          # a ruled sheet: its lines show
                yy = np.arange(PH)[:, None]
                ln = (np.mod(yy - c[1], 7.1 * px_mm) < 0.6).astype(np.float32)
                sheet_tex = sheet_tex * (1 - 0.15 * ln[..., None])
            img = img * (1 - m[..., None]) + sheet_tex * m[..., None]
    T = np.float64([[1 / k, 0, -pad * W], [0, 1 / k, -pad * H], [0, 0, 1]])   # plane px -> sheet px
    Mp = M.astype(np.float64) @ T
    return cv2.warpPerspective(img, Mp, (OW, OH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def background(kind, OH, OW, rng):
    yy, xx = np.mgrid[0:OH, 0:OW].astype(np.float32)
    if kind == "wood":
        base = np.array([(178, 136, 96), (120, 86, 60), (196, 160, 120), (150, 110, 78)][rng.integers(4)], np.float32)
        vert = rng.random() < 0.5
        a, b = (xx, yy) if vert else (yy, xx)
        warp = smooth_noise((OH, OW), 400, rng) * 30
        rings = np.sin((a + warp) * rng.uniform(0.02, 0.05)) * 0.5 + 0.5
        streak = cv2.GaussianBlur(rng.normal(0, 1, (OH, OW)).astype(np.float32), (0, 0),
                                  sigmaX=40 if not vert else 1.2, sigmaY=1.2 if not vert else 40)
        f = 1 + 0.08 * (rings - 0.5) + 0.05 * streak / (streak.std() + 1e-6)
        plank = rng.uniform(500, 900)
        seam = np.abs(((b + rng.uniform(0, plank)) % plank) - plank / 2) > plank / 2 - 3
        f = f * np.where(seam, 0.6, 1.0)
        return base * f[..., None]
    if kind == "white_desk":
        base = np.array([(232, 232, 228), (214, 216, 218), (226, 222, 214)][rng.integers(3)], np.float32)
        f = 1 + 0.02 * smooth_noise((OH, OW), 300, rng) + 0.012 * rng.normal(0, 1, (OH, OW)).astype(np.float32)
        return base * f[..., None]
    if kind == "cloth":
        base = np.array([(70, 90, 130), (150, 140, 120), (100, 100, 104), (140, 60, 60)][rng.integers(4)], np.float32)
        p = rng.uniform(5, 8)
        weave = np.sin(xx * 2 * np.pi / p) * np.sin(yy * 2 * np.pi / p)
        folds = smooth_noise((OH, OW), 500, rng)
        f = 1 + 0.06 * weave + 0.10 * folds + 0.03 * rng.normal(0, 1, (OH, OW)).astype(np.float32)
        return base * f[..., None]
    if kind == "book":                                     # on a book lying on a desk
        desk = background("wood" if rng.random() < 0.5 else "white_desk", OH, OW, rng)
        cov = np.array([(40, 70, 120), (150, 40, 40), (40, 100, 70), (220, 200, 150)][rng.integers(4)], np.float32)
        x0, y0 = int(OW * rng.uniform(0.0, 0.08)), int(OH * rng.uniform(0.0, 0.06))
        x1, y1 = int(OW * rng.uniform(0.92, 1.05)), int(OH * rng.uniform(0.94, 1.05))
        m = np.zeros((OH, OW), np.float32)
        cv2.rectangle(m, (x0, y0), (x1, y1), 1.0, -1)
        sh = cv2.GaussianBlur(np.roll(np.roll(m, 12, 0), 10, 1), (0, 0), 14)
        desk *= (1 - 0.5 * sh)[..., None]
        book = cov * (1 + 0.04 * smooth_noise((OH, OW), 200, rng))[..., None]
        return desk * (1 - m[..., None]) + book * m[..., None]
    if kind == "stack":                                    # other sheets under this one
        out = background("wood" if rng.random() < 0.6 else "white_desk", OH, OW, rng)
        for k in range(rng.integers(1, 3)):
            m = np.zeros((OH, OW), np.float32)
            c = (OW / 2 + rng.uniform(-0.08, 0.08) * OW, OH / 2 + rng.uniform(-0.06, 0.06) * OH)
            box = cv2.boxPoints((c, (OW * 0.86, OH * 0.86), rng.uniform(-6, 6)))
            cv2.fillConvexPoly(m, box.astype(np.int32), 1.0, cv2.LINE_AA)
            sh = cv2.GaussianBlur(np.roll(np.roll(m, 8, 0), 6, 1), (0, 0), 10)
            out *= (1 - 0.35 * sh)[..., None]
            pc = np.array([246, 245, 240], np.float32) * rng.uniform(0.92, 1.0)
            out = out * (1 - m[..., None]) + pc * m[..., None]
        return out
    raise ValueError(kind)


# ------------------------------------------------------------------ light and camera

def lighting(kind, OH, OW, rng):
    """multiplicative light (OH, OW, 3) over the whole frame"""
    yy, xx = np.mgrid[0:OH, 0:OW].astype(np.float32)
    u, v = xx / OW - 0.5, yy / OH - 0.5
    gx, gy = rng.uniform(-1, 1, 2)
    L = 1.0 + 0.10 * (gx * u + gy * v) * 2
    tint = np.array([1.0, 1.0, 1.0], np.float32)
    if kind == "daylight":
        tint = np.array([0.97, 1.0, 1.04], np.float32)
        L *= 1.04
    elif kind == "lamp":
        cx, cy = rng.uniform(-0.6, 0.6), rng.uniform(-0.8, -0.3)
        d2 = (u - cx) ** 2 + (v - cy) ** 2
        L = 0.62 + 0.52 * np.exp(-d2 / rng.uniform(0.5, 0.9))
        tint = np.array([1.07, 1.0, 0.84], np.float32)
    elif kind == "shadow":                                 # a hand or the phone between light and paper
        sh = np.zeros((OH, OW), np.float32)
        side = rng.integers(4)
        cx = OW * (rng.uniform(0.2, 0.8) if side in (0, 2) else (0.05 if side == 1 else 0.95))
        cy = OH * (rng.uniform(0.3, 0.8) if side in (1, 3) else (1.02 if side == 0 else -0.02))
        ex, ey = OW * rng.uniform(0.12, 0.2), OH * rng.uniform(0.15, 0.3)
        cv2.ellipse(sh, (int(cx), int(cy)), (int(ex), int(ey)), rng.uniform(-30, 30), 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), OW * 0.04)
        L = L * (1 - rng.uniform(0.2, 0.35) * sh)
        tint = np.array([1.03, 1.0, 0.93], np.float32)
    elif kind == "flash":
        # the phone is held a little off the paper's axis, so the flash's reflection sits off-centre, and a
        # real one is a soft bright patch, not a white disc (P12: a centred, blown-out spot looked fake)
        cx = rng.choice([-1, 1]) * rng.uniform(0.25, 0.55)
        cy = rng.choice([-1, 1]) * rng.uniform(0.15, 0.5)
        d2 = (u - cx) ** 2 + (v - cy) ** 2
        L = 0.84 + 0.24 * np.exp(-d2 / 0.14) + 0.07 * np.exp(-d2 / 0.012)     # broad hotspot, faint glare
        tint = np.array([1.0, 1.0, 1.02], np.float32)
    elif kind == "classroom":
        # neutral-cool overhead fluorescent lighting with gentle dual-center falloff
        cx1, cy1 = rng.uniform(-0.45, -0.15), rng.uniform(-0.55, -0.15)
        cx2, cy2 = rng.uniform(0.15, 0.45), rng.uniform(-0.55, -0.15)
        d1 = (u - cx1) ** 2 + (v - cy1) ** 2
        d2 = (u - cx2) ** 2 + (v - cy2) ** 2
        L = 0.88 + 0.11 * np.exp(-d1 / rng.uniform(0.35, 0.65)) + 0.11 * np.exp(-d2 / rng.uniform(0.35, 0.65))
        L = L + 0.04 * (gx * u + gy * v)
        tint = np.array([0.96, 1.0, 1.03], np.float32)
    elif kind == "warm_desk":
        # warm desk-lamp gradient with subtle paper-edge contrast
        cx = rng.choice([-1, 1]) * rng.uniform(0.25, 0.55)
        cy = rng.uniform(-0.65, -0.25)
        d2 = (u - cx) ** 2 + (v - cy) ** 2
        edge = u ** 2 + v ** 2
        L = 0.72 + 0.38 * np.exp(-d2 / rng.uniform(0.45, 0.80)) - 0.08 * edge
        tint = np.array([1.08, 0.99, 0.82], np.float32)
    L = L * (1 - 0.30 * (u ** 2 + v ** 2) * (1.5 if kind == "flash" else 1.0))    # lens vignette
    return L[..., None] * tint


def barrel(img, k):
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = (xx - W / 2) / W, (yy - H / 2) / W
    r2 = u * u + v * v
    f = 1 + k * r2
    return cv2.remap(img, (u * f * W + W / 2).astype(np.float32), (v * f * W + H / 2).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _jpeg(img, q):
    from PIL import Image
    ok, buf = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
    return Image.fromarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1])


# ------------------------------------------------------------------ looks

def _frame(alpha, spec, rng, ink, kind, scene, back, scale=0.82, pics=None):
    """the sheet photographed on the desk: (image float, corner points of the sheet, frame size)"""
    H, W = alpha.shape
    stock = scene["stock"]
    page = sheet(alpha, spec, rng, ink, kind, stock, back, pics=pics)
    mask, holes = sheet_mask(H, W, stock, rng)
    h = height_field(H, W, scene["deform"], rng)
    ldir = rng.uniform(-1, 1, 2)
    page, mask = apply_height(page, mask, h, rng, ldir)
    OW, OH = W, H
    scale = scene.get("fill", rng.uniform(0.85, 0.95))    # people fill the frame with the page
    w, hh = W * scale, H * scale
    cx, cy = OW / 2 + rng.uniform(-0.025, 0.025) * OW, OH / 2 + rng.uniform(-0.02, 0.02) * OH
    t = scene["tilt"]
    jit = lambda: rng.uniform(-0.035, 0.035) * t
    tilt = rng.uniform(-0.04, 0.04) * t
    rot = np.deg2rad(rng.uniform(-3, 3) * t)
    pts = np.float32([[-w / 2 * (1 - tilt), -hh / 2], [w / 2 * (1 - tilt), -hh / 2],
                      [w / 2 * (1 + tilt), hh / 2], [-w / 2 * (1 + tilt), hh / 2]])
    R = np.float32([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    dst = pts @ R.T + [cx, cy]
    dst = (dst + np.float32([[jit() * w, jit() * hh * 0.5] for _ in range(4)])).astype(np.float32)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, M, (OW, OH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    m = cv2.warpPerspective(mask, M, (OW, OH), flags=cv2.INTER_LINEAR)
    bg = plane_background(scene["background"], M, OW, OH, W, H, rng)
    if bg is None:                                         # no texture files: drawn surfaces
        bg = background(scene["background"], OH, OW, rng)
    if stock == "exercise":                                # the book's cover is a little larger
        cov = np.array([(60, 110, 170), (70, 140, 90), (220, 140, 60), (200, 80, 90)][rng.integers(4)], np.float32)
        big = cv2.getPerspectiveTransform(src, dst + np.float32([[-6, -6], [14, -6], [14, 16], [-6, 16]]) * W / 800)
        cm = cv2.warpPerspective(np.ones((H, W), np.float32), big, (OW, OH))
        bg = bg * (1 - cm[..., None]) + cov * cm[..., None]
    # the sheet's shadow on what is under it (a lifted part throws it further)
    hs = cv2.warpPerspective(h, M, (OW, OH))
    lift = float(np.percentile(hs[m > 0.5], 95)) if (m > 0.5).any() else 0.0
    off = 2.5 + 0.4 * lift                                 # paper flat on the desk: hardly any shadow
    sh = cv2.GaussianBlur(cv2.warpAffine(m, np.float32([[1, 0, -off * ldir[0] + 1.5], [0, 1, off * 1.1]]), (OW, OH)),
                          (0, 0), 3.5 + 0.35 * off)
    bg *= (1 - (0.28 + 0.12 * min(lift / 40.0, 1.0)) * sh)[..., None]
    img = warped * m[..., None] + bg * (1 - m[..., None])
    if stock == "spiral":                                  # the wire coil through the holes
        for (hx, hy) in holes:
            p = cv2.perspectiveTransform(np.float32([[[hx, hy]]]), M)[0, 0]
            e = cv2.perspectiveTransform(np.float32([[[hx - 0.03 * W, hy]]]), M)[0, 0]
            r = float(np.linalg.norm(p - e))
            c = ((p + e) / 2).astype(int)
            ang = float(np.degrees(np.arctan2(*(p - e)[::-1])))
            cv2.ellipse(img, tuple(int(v) for v in c), (int(r / 2 + 4), int(0.011 * W)), ang, 180, 360,
                        (60, 60, 64), int(0.0035 * W) + 2, cv2.LINE_AA)
            cv2.ellipse(img, tuple(int(v) for v in c), (int(r / 2 + 4), int(0.011 * W)), ang, 200, 300,
                        (190, 190, 196), max(1, int(0.0012 * W)), cv2.LINE_AA)
    if not scene.get("show_bg", False):
        # close up on the page, nothing of the desk: the largest upright rectangle inside the sheet
        # (its corners and lifted parts included), then a little more cropped off each side
        x0 = max(dst[0, 0], dst[3, 0]); x1 = min(dst[1, 0], dst[2, 0])
        y0 = max(dst[0, 1], dst[1, 1]); y1 = min(dst[2, 1], dst[3, 1])
        mg = rng.uniform(0.004, 0.018, 4)
        x0, x1 = x0 + mg[0] * W, x1 - mg[1] * W
        y0, y1 = y0 + mg[2] * H, y1 - mg[3] * H
        for _ in range(30):                                   # shrink while any desk shows
            a, b, c, d = int(max(x0, 0)), int(min(x1, OW)), int(max(y0, 0)), int(min(y1, OH))
            if m[c:d, a:b].min() > 0.98:
                break
            x0, x1, y0, y1 = x0 + 0.004 * W, x1 - 0.004 * W, y0 + 0.004 * H, y1 - 0.004 * H
        a, b, c, d = int(max(x0, 0)), int(min(x1, OW)), int(max(y0, 0)), int(min(y1, OH))
        img = img[c:d, a:b]
        nh = int(OW * (d - c) / max(b - a, 1))
        img = cv2.resize(img, (OW, nh), interpolation=cv2.INTER_LINEAR)
        OH = nh
        dst = (dst - [a, c]) * (OW / max(b - a, 1))
    return img, dst, M, (OW, OH)


def photo(alpha, spec, seed=0, ink="gel", kind="gel", scene=None, back=None, pics=None):
    rng = np.random.default_rng(seed)
    scene = dict(random_scene(rng, (spec or {}).get("stock", "print")), **(scene or {}))
    img, dst, M, (OW, OH) = _frame(alpha, spec, rng, ink, kind, scene, back, pics=pics)
    light = lighting(scene["light"], OH, OW, rng)
    img = img * light
    if scene["light"] == "flash":                          # glare washes out the ink a little, where the light is
        g = np.clip((light[..., 0] - 1.0) / 0.12, 0, 1)
        img = img + (255 - img) * g[..., None] * 0.25
    img = barrel(img, -0.05 * scene["distortion"])
    # defocus: sharp at one point, softer away from it (shallow phone depth of field)
    b = 0.8 + 1.0 * scene["blur"]
    far = cv2.GaussianBlur(img, (0, 0), b * 2.2)
    near = cv2.GaussianBlur(img, (0, 0), b * 0.6)
    yy, xx = np.mgrid[0:OH, 0:OW].astype(np.float32)
    fx, fy = rng.uniform(0.3, 0.7) * OW, rng.uniform(0.3, 0.7) * OH
    t = np.clip(np.hypot((xx - fx) / OW, (yy - fy) / OH) * 1.4 * scene["blur"], 0, 1)[..., None]
    img = near * (1 - t) + far * t
    # phone sensor: smaller than 300 dpi, noise in light and colour, sharpening, JPEG
    img = cv2.resize(np.clip(img, 0, 255), (int(OW * 0.6), int(OH * 0.6)), interpolation=cv2.INTER_AREA)
    n = scene["noise"]
    img += rng.normal(0, 2.5 * n + 1, img.shape[:2]).astype(np.float32)[..., None]
    img += rng.normal(0, 1.5 * n, img.shape).astype(np.float32)
    img = img + 0.35 * (img - cv2.GaussianBlur(img, (0, 0), 1.5))
    return _jpeg(img, scene["jpeg"])


def scan(alpha, spec, seed=0, ink="gel", kind="gel", back=None, pics=None):
    rng = np.random.default_rng(seed)
    H, W = alpha.shape
    stock = (spec or {}).get("stock", "print")
    page = sheet(alpha, spec, rng, ink, kind, stock, back, fibre=1.2, pics=pics)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    light = 1.0 - 0.025 * ((xx / W - 0.5) ** 2 * 2 + (yy / H - 0.5) ** 2) - 0.04 * np.clip(1 - xx / (0.04 * W), 0, 1) ** 2
    page = page * light[..., None] * 0.99 + 3.0
    mask, _ = sheet_mask(H, W, stock, rng)
    lid = np.array([236, 236, 234], np.float32)
    page = page * mask[..., None] + lid * (1 - mask[..., None])
    ang = rng.uniform(-0.7, 0.7)
    M = cv2.getRotationMatrix2D((W / 2 + rng.uniform(-8, 8), H / 2), ang, 1.0)
    out = cv2.warpAffine(page, M, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(float(v) for v in lid))
    out += rng.normal(0, 2.0, out.shape).astype(np.float32)
    out = cv2.GaussianBlur(out, (0, 0), 0.6)
    return _jpeg(out, 84)


def scanapp(alpha, spec, seed=0, ink="gel", kind="gel", mode="color", back=None, scene=None, pics=None):
    """a phone scanning app: the photo is flattened to the page (its corner detection a little off),
    lit evenly and given contrast; gray / bw as the app's filters"""
    rng = np.random.default_rng(seed)
    sc = dict(random_scene(rng, (spec or {}).get("stock", "print")), **(scene or {}))
    sc["background"] = sc["background"] if sc["background"] != "stack" else "wood"
    sc["show_bg"] = True                                  # the app finds the page's corners on the desk
    img, dst, M, (OW, OH) = _frame(alpha, spec, rng, ink, kind, sc, back, pics=pics)
    img = img * lighting(sc["light"] if sc["light"] != "flash" else "lamp", OH, OW, rng)
    img = cv2.GaussianBlur(img, (0, 0), 0.9)
    H, W = alpha.shape
    oW, oH = int(W * 0.66), int(H * 0.66)                 # ~200 dpi output
    # the app's corners: a little off, and a little inside the sheet (apps crop rather than show desk)
    ctr = dst.mean(0)
    found = (dst + (ctr - dst) * rng.uniform(0.014, 0.022) + rng.normal(0, 0.0012 * W, dst.shape)).astype(np.float32)
    Mi = cv2.getPerspectiveTransform(found, np.float32([[0, 0], [oW, 0], [oW, oH], [0, oH]]))
    flat = cv2.warpPerspective(img, Mi, (oW, oH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    flat += rng.normal(0, 2.0, flat.shape).astype(np.float32)
    # even light: divide by the paper's own brightness (a large closing + blur)
    bgl = np.stack([cv2.GaussianBlur(cv2.morphologyEx(flat[..., c], cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)),
                                     (0, 0), 25) for c in range(3)], 2)
    norm = np.clip(flat / (bgl + 1e-3) * 245, 0, 255)
    if mode == "color":
        out = np.clip((norm - 25) * 1.12, 0, 255)
        out = out + 0.5 * (out - cv2.GaussianBlur(out, (0, 0), 1.2))
    elif mode == "gray":
        g = np.clip((norm.mean(2) - 30) * 1.2, 0, 255)
        out = np.repeat(g[..., None], 3, 2)
    else:
        # the app's black-and-white filter: paper to pure white, ink to near black, edges kept
        # soft (a tone curve on the evenly lit page, not a hard threshold)
        g = norm.mean(2)
        ink_lv = np.percentile(g, 0.5)
        t = np.clip((g - ink_lv) / max(225 - ink_lv, 1), 0, 1)
        t = t ** 1.6                                        # light greys (rulings) fade, strokes stay dark
        g = 255 * np.clip(t * 1.08, 0, 1)
        g = g + 0.6 * (g - cv2.GaussianBlur(g, (0, 0), 1.0))
        out = np.repeat(np.clip(g, 0, 255)[..., None], 3, 2)
    return _jpeg(out, 80)


def ipad(alpha, spec, seed=0, ink=(18, 18, 20), kind="gel", pics=None):
    """the electronic page: flat template, crisp ink (what a notes app shows / exports as PNG)"""
    from PIL import Image
    H, W = alpha.shape
    paper = _paper_base(spec, H, W)
    pl = pics_layer(H, W, pics)
    if pl is not None:                                      # an inserted picture sits on the template
        paper = paper * (1 - pl[1][..., None]) + pl[0] * pl[1][..., None]
    a = alpha.astype(np.float32)[..., None] / 255.0
    col = ink_rgb(ink, spec, kind, default=(18, 18, 20))
    if kind == "pencil":
        a = a * 0.85
    out = paper * (1 - a) + col * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


# ------------------------------------------------------------------ demo

def test_alpha(seed=0, kind="gel"):
    from p1.page import H, W, Pen
    pen = Pen(4.0, seed, kind=kind)
    rng = np.random.default_rng(seed)
    alpha = np.zeros((H, W), np.uint8)
    for k in range(34):
        y = 420 + k * 85
        cv2.putText(alpha, "handwriting look test 12345 x^2+y^2", (220, y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.0, 255, 4,
                    cv2.LINE_AA)
    return alpha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default="runs/p9/photo_demo")
    a = ap.parse_args()
    from p1.page import PAPERS
    os.makedirs(a.demo, exist_ok=True)
    alpha = test_alpha()
    back = np.roll(test_alpha(1), 40, 0)
    spec = PAPERS["ruled_medium"]
    for k, (opt, vals) in enumerate([("stock", STOCKS), ("deform", DEFORMS), ("background", BACKGROUNDS), ("light", LIGHTS)]):
        for v in vals:
            sc = {opt: v}
            sp = dict(spec, stock=v) if opt == "stock" else spec
            photo(alpha, sp, seed=k * 10, scene=sc, back=back).save(f"{a.demo}/{opt}_{v}.jpg", quality=88)
    for kind in ("gel", "ballpoint", "fountain", "pencil"):
        photo(alpha, spec, seed=5, kind=kind, ink="blue", scene={"deform": "flat", "light": "daylight"}).save(
            f"{a.demo}/pen_{kind}.jpg", quality=88)
    scan(alpha, spec, 3, back=back).save(f"{a.demo}/scan.jpg", quality=88)
    for m in ("color", "gray", "bw"):
        scanapp(alpha, spec, 4, mode=m, back=back).save(f"{a.demo}/scanapp_{m}.jpg", quality=88)
    print("demo ->", a.demo)


if __name__ == "__main__":
    main()
