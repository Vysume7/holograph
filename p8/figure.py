"""P8: a LaTeX figure (tikz, pgfplots, circuitikz, chemfig, tikz-cd) drawn by hand.

The figure is compiled by XeLaTeX (standalone, same fonts and math setup as p6.texmath) and its PDF
read back with PyMuPDF:
  * every vector path (lines, Bezier curves, rectangles) becomes pen strokes: resampled, then
      freehand  a slow wobble along the line, ends a little off, circles not quite closed
      ruler     straight segments stay straight (only their ends move), curves freehand
  * filled shapes: small ones (arrowheads, dots) are drawn as their outline in one stroke, as a hand
    draws an arrowhead; large fills (shading, filled areas) are left out; white fills are ignored
  * every character (labels, axis numbers, node text) is written by the person's formula writer
    (p1.formula.Writer.draw), so labels look like the rest of the page

  python -m p8.figure --name me_auto --tex fig.tex --out runs/p8/fig.png      # one figure alone

layout(tex) is cached per source (data/p8/fig_cache.pkl); draw(...) is random and per page.
"""
import argparse
import hashlib
import math
import os
import pickle
import re
import subprocess
import tempfile

import numpy as np

FIG_PRE = r"""\usepackage{tikz}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepackage{circuitikz}
\usepackage{chemfig}
\setchemfig{double bond sep=4.5pt}
\usepackage{tikz-cd}
\usetikzlibrary{arrows.meta,calc,angles,quotes,decorations.pathreplacing,decorations.markings,positioning,shapes,patterns,intersections,automata,trees,backgrounds}
"""
CACHE = "data/p8/fig_cache.pkl"
VERSION = 4          # 4: white boxes recorded as masks; 3: math with "=" in a key value is braced (l=$t=0$); 2: wider chemfig double bonds


def source(tex):
    """what goes into the standalone document for a figure block"""
    t = tex.strip()
    # a key's value with "=" inside math, as students write it (l=$t=0$), would be split by pgfkeys: brace it
    t = re.sub(r"(?<=[\w^_<>'\"]=)\$([^${}]*=[^$]*)\$(?=\s*[,\]])", r"{$\1$}", t)
    if re.match(r"\\begin\{(tikzpicture|circuitikz|tikzcd)\}", t) or t.startswith("\\chemfig") or t.startswith("\\schemestart"):
        return t
    if re.match(r"\\begin\{axis\}", t):
        return "\\begin{tikzpicture}" + t + "\\end{tikzpicture}"
    return "\\begin{tikzpicture}" + t + "\\end{tikzpicture}"


def _preamble():
    from p6.texmath import PREAMBLE
    pre = PREAMBLE.replace("\\documentclass[10pt]{article}", "\\documentclass[border=2pt]{standalone}")
    pre = pre.replace("\\usepackage{physics}\n", "")          # physics redefines \div etc. that tikz libraries use
    return pre + FIG_PRE


def compile_fig(tex):
    """-> {"w", "h" (pt), "paths": [{"pts": (N,2) pt, "closed", "fill", "stroke", "width", "kind"}],
          "glyphs": [glyph dicts, box in pt]} or {"error": msg}"""
    import pymupdf
    from p6.texmath import BP2PT, _merge_hpieces, _merge_pieces, page_glyphs, texbin
    src = _preamble() + "\\begin{document}\n" + source(tex) + "\n\\end{document}\n"
    with tempfile.TemporaryDirectory(prefix="fn_fig") as d:
        open(os.path.join(d, "f.tex"), "w", encoding="utf-8").write(src)
        r = subprocess.run([os.path.join(texbin(), "xelatex"), "-interaction=nonstopmode", "-halt-on-error", "f.tex"],
                           cwd=d, capture_output=True, text=True, errors="replace", timeout=300)
        pdf = os.path.join(d, "f.pdf")
        if not os.path.exists(pdf):
            log = open(os.path.join(d, "f.log"), errors="replace").read() if os.path.exists(os.path.join(d, "f.log")) else r.stdout
            err = next((ln for ln in log.split("\n") if ln.startswith("!")), "TeX failed")
            return {"error": err}
        with pymupdf.open(pdf) as doc:
            page = doc[0]
            u = lambda x, y: (x * BP2PT, y * BP2PT)
            raw_glyphs = page_glyphs(page, u)
            drawings = page.get_drawings()
            w, h = page.rect.width * BP2PT, page.rect.height * BP2PT
        glyphs = _merge_hpieces(_merge_pieces(raw_glyphs))
        paths, masks = [], []
        for dr in drawings:
            fill, col = dr.get("fill"), dr.get("color")
            kind = dr.get("type", "s")
            if kind == "f" and fill is not None and min(fill) > 0.9:     # white fill: a background, not drawn,
                q = dr["rect"]                                           # but it hides what was drawn before it
                if max(q.width, q.height) * BP2PT < 60:                  # (a label's white box on an edge)
                    masks.append({"box": [q.x0 * BP2PT, q.y0 * BP2PT, q.x1 * BP2PT, q.y1 * BP2PT], "after": len(paths)})
                continue
            pts, polys = [], []

            def flush():
                if len(pts) >= 2:
                    polys.append(np.array(pts, float))
                pts.clear()
            for it in dr["items"]:
                op = it[0]
                if op == "l":
                    a, b = it[1], it[2]
                    seg = [(a.x, a.y), (b.x, b.y)]
                elif op == "c":
                    a, c1, c2, b = it[1], it[2], it[3], it[4]
                    t = np.linspace(0, 1, 14)[:, None]
                    P = (1 - t) ** 3 * np.array([a.x, a.y]) + 3 * (1 - t) ** 2 * t * np.array([c1.x, c1.y]) \
                        + 3 * (1 - t) * t ** 2 * np.array([c2.x, c2.y]) + t ** 3 * np.array([b.x, b.y])
                    seg = [tuple(p) for p in P]
                elif op == "re":
                    q = it[1]
                    seg = [(q.x0, q.y0), (q.x1, q.y0), (q.x1, q.y1), (q.x0, q.y1), (q.x0, q.y0)]
                    flush()
                elif op == "qu":
                    q = it[1]
                    seg = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)]
                    flush()
                else:
                    continue
                if pts and np.hypot(pts[-1][0] - seg[0][0], pts[-1][1] - seg[0][1]) > 0.3:
                    flush()
                pts.extend(seg if not pts else seg[1:])
            flush()
            for P in polys:
                P = P * BP2PT
                paths.append({"pts": P, "closed": bool(dr.get("closePath")) or np.hypot(*(P[0] - P[-1])) < 0.3,
                              "fill": kind in ("f", "fs"), "stroke": kind in ("s", "fs"),
                              "width": (dr.get("width") or 0.4) * BP2PT, "kind": "curve" if any(it[0] == "c" for it in dr["items"]) else "line"})
    return {"w": w, "h": h, "paths": paths, "glyphs": glyphs, "masks": masks}


_MEM = {}


def layout(tex):
    key = hashlib.sha1((f"v{VERSION}\0" + _preamble() + tex).encode()).hexdigest()
    if key not in _MEM:
        disk = {}
        if os.path.exists(CACHE):
            try:
                disk = pickle.load(open(CACHE, "rb"))
            except Exception:
                disk = {}
        if key in disk:
            _MEM[key] = disk[key]
        else:
            _MEM[key] = compile_fig(tex)
            disk[key] = _MEM[key]
            os.makedirs(os.path.dirname(CACHE), exist_ok=True)
            tmp = CACHE + f".tmp{os.getpid()}"
            pickle.dump(disk, open(tmp, "wb"))
            os.replace(tmp, CACHE)
    return _MEM[key]


# ------------------------------------------------------------------ the hand

def _resample(P, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    if d[-1] < 1e-6:
        return P[:1]
    n = max(2, int(d[-1] / step) + 1)
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])], 1)


def _wobble(P, rng, amp, wave):
    """a slow sideways drift along the line (sum of two random sines), zero at neither end"""
    if len(P) < 3:
        return P
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    tang = np.gradient(P, axis=0)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    off = np.zeros(len(P))
    for k in (1.0, 2.7):
        off += amp / k * np.sin(2 * math.pi * d / (wave * k) + rng.uniform(0, 2 * math.pi))
    return P + nrm * off[:, None]


def _straight_runs(P, tol=0.02):
    """split a polyline at its corners -> list of pieces"""
    out, start = [], 0
    for i in range(1, len(P) - 1):
        a, b = P[i] - P[i - 1], P[i + 1] - P[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na > 1e-6 and nb > 1e-6 and np.dot(a, b) / (na * nb) < 0.9:
            out.append(P[start:i + 1])
            start = i
    out.append(P[start:])
    return out


def _unmasked(fig):
    """the paths with what later white boxes cover cut out (TikZ draws an edge, then the label's
    white box over it): -> paths, a path split into pieces where it ran under a box"""
    masks = fig.get("masks") or []
    if not masks:
        return fig["paths"]
    out = []
    for i, p in enumerate(fig["paths"]):
        boxes = [m["box"] for m in masks if m["after"] > i]
        if not boxes or (p["fill"] and not p["stroke"]):
            out.append(p)
            continue
        P = _resample(p["pts"], 0.4)
        inside = np.zeros(len(P), bool)
        for x0, y0, x1, y1 in boxes:
            inside |= (P[:, 0] > x0 + 0.3) & (P[:, 0] < x1 - 0.3) & (P[:, 1] > y0 + 0.3) & (P[:, 1] < y1 - 0.3)
        if not inside.any():
            out.append(p)
            continue
        cuts = np.flatnonzero(np.diff(np.r_[1, inside.astype(int), 1]))      # runs of points outside
        for a, b in zip(cuts[::2], cuts[1::2]):
            if b - a >= 2:
                out.append(dict(p, pts=P[a:b], closed=False))
    return out


def hand_paths(fig, k, em, rng, mode="freehand", wobble=1.0):
    """the figure's paths as pen strokes in px (k px per pt), y down, origin top left"""
    w = max(0.0, float(wobble))
    out = []
    for p in _unmasked(fig):
        P = p["pts"] * k
        size = np.ptp(P, axis=0).max() if len(P) else 0
        if p["fill"] and not p["stroke"]:
            if size > 0.9 * em:                       # a filled area: not drawn
                continue
            # arrowhead or dot: its outline in one go
            P = _resample(P, 0.03 * em)
            out.append(P + rng.normal(0, 0.006 * em * w, P.shape))
            continue
        if size < 0.02 * em:
            continue
        pieces = [P] if p["kind"] == "curve" or mode == "freehand" else _straight_runs(P)
        for Q in pieces:
            L = np.hypot(*np.diff(Q, axis=0).T).sum()
            if mode == "ruler" and p["kind"] == "line" and len(Q) == 2:
                a = Q[0] + rng.normal(0, 0.02 * em * w, 2)
                b = Q[-1] + rng.normal(0, 0.02 * em * w, 2)
                R = _resample(np.stack([a, b]), 0.1 * em)
                out.append(R + rng.normal(0, 0.002 * em * w, R.shape))
                continue
            R = _resample(Q, 0.06 * em)
            amp = min(0.045 * em, 0.012 * em + 0.01 * L) * w
            R = _wobble(R, rng, amp, wave=max(2.5 * em, 0.6 * L))
            R[0] += rng.normal(0, 0.02 * em * w, 2)       # ends a little off
            R[-1] += rng.normal(0, 0.02 * em * w, 2)
            if p["closed"] and len(R) > 6:            # a closed curve: overshoot or a small gap
                cut = rng.integers(-2, 3)
                R = R[:cut] if cut < 0 else np.vstack([R, R[1:1 + cut]])
            out.append(R)
    return out


GEOM = 0.7     # geometry: a hand sketches smaller than print
LABEL = 0.85   # labels: a little smaller than running text, so they keep clear of the lines


def labels(glyphs):
    """split a figure's glyphs into labels: glyphs side by side on one line (a base and its scripts),
    or stacked tightly, belong together. The formula writer reads its input as one line (scripts hang
    on the nearest base to their left, what follows a script moves with it), so two labels given to it
    at once would trade subscripts."""
    n = len(glyphs)
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    B = [g["box"] for g in glyphs]
    for a in range(n):
        for b in range(a + 1, n):
            (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = B[a], B[b]
            h = max(ay1 - ay0, by1 - by0, 1e-6)
            yov = min(ay1, by1) - max(ay0, by0)            # vertical overlap
            xgap = max(bx0 - ax1, ax0 - bx1)               # horizontal gap
            xov = min(ax1, bx1) - max(ax0, bx0)
            ygap = max(by0 - ay1, ay0 - by1)
            if (yov > -0.15 * h and xgap < 0.45 * h) or (xov > 0 and ygap < 0.15 * h):
                par[find(a)] = find(b)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [[glyphs[i] for i in sorted(ix, key=lambda i: B[i][0])] for ix in groups.values()]


def draw(fig, writer, em, rng, mode="freehand", max_w=None, max_h=None, wobble=None):
    """-> (strokes in px with origin top left, width, height, missing glyphs). The figure is set so
    that its 10 pt text comes out as large as the page's formulas (em = the formula em, px), shrunk
    to max_w if wider."""
    if wobble is None:
        wobble = float(os.environ.get("HOLOGRAPH_FIG_WOBBLE", "1.0"))
    k = GEOM * em / 10.0                  # a hand sketches smaller than print, but writes its labels at its own size
    if max_w and fig["w"] * k > max_w:
        k = max_w / fig["w"]
    if max_h and fig["h"] * k > max_h:
        k = max_h / fig["h"]
    kt = min(LABEL * em / 10.0, k / GEOM)  # the labels: near the page's size (less if the figure had to shrink a lot)
    strokes = hand_paths(fig, k, kt * 10.0, rng, mode, wobble=wobble)
    gl = []
    for g in fig["glyphs"]:
        h = dict(g)
        x0, y0, x1, y1 = g["box"]
        cx, cy = (x0 + x1) / 2 * k, (y0 + y1) / 2 * k
        cjk = 0.82 if g["cp"] >= 0x2E80 else 1.0          # a CJK box is the full em: the ink would touch its neighbours
        hw, hh = (x1 - x0) / 2 * kt * cjk, (y1 - y0) / 2 * kt * cjk
        h["box"] = [cx - hw, cy - hh, cx + hw, cy + hh]
        gl.append(h)
    missing = []
    for lab in labels(gl):                 # each label on its own: the writer treats what it gets as one formula line
        text, miss = writer.draw(lab, [], em=kt * 10.0, slant=False)
        strokes += text
        missing += miss
    if strokes:                            # labels may now reach past the drawing: measure the ink
        P = np.concatenate(strokes)
        lo = P.min(0)
        strokes = [q - lo for q in strokes]
        w_, h_ = np.ptp(P, axis=0)
        return strokes, float(w_), float(h_), missing
    return strokes, fig["w"] * k, fig["h"] * k, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tex", required=True)
    ap.add_argument("--mode", default="freehand", choices=["freehand", "ruler"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import p1.formula
    from PIL import Image
    from p1.page import Pen
    from p3.write import Profile
    p1.formula.ENGINE = "tex"
    fig = layout(open(a.tex).read())
    if "error" in fig:
        raise SystemExit(fig["error"])
    prof = Profile(a.name)
    page = prof.page(1, "blank")
    st, w, h, miss = draw(fig, page.math, 62.0, np.random.default_rng(0), a.mode)
    pen = Pen(3.6, 0)
    for q in st:
        pen.stroke(q + 60, dark=0.95)
    im = Image.fromarray(255 - pen.alpha()).crop((0, 0, int(w + 140), int(h + 140)))
    im.save(a.out)
    print(a.out, f"{w:.0f}x{h:.0f}px", "missing", miss)


if __name__ == "__main__":
    main()
