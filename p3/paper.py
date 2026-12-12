"""P3 paper glyph sheet: a printable A4 PDF with the same items as the online sheet (p3.sheet),
and a reader that turns a scan or phone photo of the filled sheet into the online sheet's export
format, so p3.ingest works unchanged.

  sheet  (any python)  glyphsheet/paper.html + paper_layout.json; the PDF is printed from the
         HTML with headless Chrome:  python3 -m p3.paper sheet --pdf
  read   (server .venv: opencv, scipy)  photo/scan -> data/p3/export/<name>/p3/*.json
         python -m p3.paper read --image scan.jpg --name me

Page geometry (mm, A4 210 x 297): four black 6 mm squares centred at (12, 12), (198, 12),
(12, 285), (198, 285) give the homography; an extra 3 mm square right of the top-left one fixes
which corner is top-left, so the photo may be rotated. Boxes and lines are drawn in a light
blue-grey that thresholding removes; the reader keeps only dark ink.

Strokes from paper are recovered by thinning the ink to a 1-pixel skeleton and tracing it into
polylines (no pen order or direction: strokes are ordered left to right). That is enough for the
glyph shapes, the SDT style images and the line alignment; on the page every stroke is redrawn by
the same pen model anyway.
"""
import argparse
import json
import os

from p3.sheet import HELD_LINES, KIT_LINES, LETTERS, OPS, ZH

PAGE_W, PAGE_H = 210.0, 297.0
FID = [(12.0, 12.0), (198.0, 12.0), (12.0, 285.0), (198.0, 285.0)]   # TL, TR, BL, BR centres
FID_SIZE = 6.0
ORIENT = (19.0, 12.0, 3.0)        # extra square: centre x, y, size
BOX, GAP, ROW = 13.0, 3.6, 17.6    # box side, gap, row pitch (label above the box)
X0 = 20.0
LINE_W, LINE_H = 170.0, 13.0
GUIDE = "#b9c6d8"


def layout():
    """Every writing area in page mm: [{key, sample, part, kind, text, latex, x, y, w, h}], plus
    printed headings and labels for the HTML."""
    cells, heads = [], []
    y = 35.0

    def head(t, sub):
        nonlocal y
        heads.append({"x": X0, "y": y, "text": t, "sub": sub})
        y += 5.5

    def boxes(items):
        nonlocal y
        for i, it in enumerate(items):
            if i and i % 10 == 0:
                y += ROW
            c = i % 10
            cells.append({**it, "x": X0 + c * (BOX + GAP), "y": y + 4.0, "w": BOX, "h": BOX})
        y += ROW + 0.8
    head("1　汉字", "每个字写一遍")
    boxes([{"key": f"zh-{i}", "sample": 0, "part": "zh", "kind": "box", "text": c, "latex": c} for i, c in enumerate(ZH)])
    head("2　数字", "每个写两遍，两遍不必一样")
    boxes([{"key": f"dg-{i}", "sample": j, "part": "dg", "kind": "box", "text": c, "latex": c}
           for j in range(2) for i, c in enumerate("0123456789")])
    head("3　字母和符号", "每个写一遍；根号和分数线不用写")
    boxes([{"key": f"en-{i}", "sample": 0, "part": "en", "kind": "box", "text": c, "latex": c} for i, c in enumerate(LETTERS)] +
          [{"key": f"op-{i}", "sample": 0, "part": "op", "kind": "box", "text": c, "latex": l} for i, (c, l) in enumerate(OPS)])
    for part, texts, title, sub in (("ln", KIT_LINES, "4　两行自然书写", "照平时的大小和速度连着写，写在横线上"),
                                    ("ho", HELD_LINES, "5　两行检验用", "写法同上；程序生成时看不到这两行")):
        head(title, sub)
        for i, t in enumerate(texts):
            cells.append({"key": f"{part}-{i}", "sample": 0, "part": part, "kind": "line", "text": t, "latex": None,
                          "x": X0, "y": y + 5.0, "w": LINE_W, "h": LINE_H})
            y += 5.0 + LINE_H + 2.0
        y += 0.5
    return cells, heads, y


def html():
    cells, heads, y_end = layout()
    assert y_end < 279, y_end
    sq = lambda x, y, s: (f'<div style="position:absolute;left:{x - s / 2:.2f}mm;top:{y - s / 2:.2f}mm;'
                          f'width:{s}mm;height:{s}mm;background:#000"></div>')
    parts = [sq(x, y, FID_SIZE) for x, y in FID] + [sq(ORIENT[0], ORIENT[1], ORIENT[2])]
    parts.append('<div class="t" style="left:20mm;top:17mm;font-size:15pt;font-weight:700">holograph 字形表（纸质版）</div>')
    parts.append('<div class="t" style="left:20mm;top:24mm;width:172mm;white-space:normal;font-size:8.6pt;line-height:1.45;color:#333">'
                 '用平时写字的笔（黑色或深蓝色最好），像平时写作业那样写，不用刻意工整。字写在浅色框或横线内，不要压到四角的黑块。'
                 '写完后平放拍照或扫描：整张纸都要拍进去，四个黑块都要看得见，光线均匀、不要有阴影。</div>')
    for h in heads:
        parts.append(f'<div class="t" style="left:{h["x"]}mm;top:{h["y"]}mm;font-size:10pt;font-weight:700">{h["text"]}'
                     f'<span style="font-weight:400;color:#555;font-size:8.4pt;margin-left:3mm">{h["sub"]}</span></div>')
    for c in cells:
        if c["kind"] == "box":
            label = c["text"]
            cls = "lab m" if c["part"] != "zh" else "lab"
            parts.append(f'<div class="{cls}" style="left:{c["x"]}mm;top:{c["y"] - 4.2:.2f}mm;width:{c["w"]}mm">{label}</div>')
            parts.append(f'<div class="box" style="left:{c["x"]}mm;top:{c["y"]}mm;width:{c["w"]}mm;height:{c["h"]}mm"></div>')
            if c["part"] in ("dg", "en", "op"):
                parts.append(f'<div class="base" style="left:{c["x"]}mm;top:{c["y"] + c["h"] * 0.74:.2f}mm;width:{c["w"]}mm"></div>')
        else:
            parts.append(f'<div class="t" style="left:{c["x"]}mm;top:{c["y"] - 4.6:.2f}mm;font-size:9.6pt">{c["text"]}</div>')
            parts.append(f'<div class="box" style="left:{c["x"]}mm;top:{c["y"]}mm;width:{c["w"]}mm;height:{c["h"]}mm;border-style:dotted"></div>')
            parts.append(f'<div class="base" style="left:{c["x"]}mm;top:{c["y"] + c["h"] * 0.78:.2f}mm;width:{c["w"]}mm;border-top-style:solid"></div>')
    parts.append('<div class="t" style="left:20mm;top:281.5mm;font-size:7.5pt;color:#777">写完拍照或扫描后发给 Claude。'
                 '只用于生成你自己的手写页面。</div>')
    css = f"""@page {{ size: A4; margin: 0; }}
html, body {{ margin: 0; padding: 0; background: #fff; }}
.page {{ position: relative; width: 210mm; height: 297mm; overflow: hidden; background: #fff; color: #111;
        font-family: "PingFang SC", "Hiragino Sans GB", "Noto Sans SC", sans-serif; }}
.t {{ position: absolute; white-space: nowrap; }}
.lab {{ position: absolute; text-align: center; font-size: 9pt; line-height: 4mm; color: #333; }}
.lab.m {{ font-family: "STIX Two Text", "Times New Roman", serif; font-size: 10pt; }}
.box {{ position: absolute; box-sizing: border-box; border: 0.25mm solid {GUIDE}; border-radius: 0.6mm; }}
.base {{ position: absolute; border-top: 0.2mm dashed {GUIDE}; }}"""
    return ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>holograph 字形表（纸质版）</title>'
            f'<style>{css}</style></head><body><div class="page">' + "".join(parts) + "</div></body></html>")


def sheet(args):
    os.makedirs("glyphsheet", exist_ok=True)
    open("glyphsheet/paper.html", "w", encoding="utf-8").write(html())
    cells, _, _ = layout()
    json.dump({"page_mm": [PAGE_W, PAGE_H], "fiducials": FID, "fid_size": FID_SIZE, "orient": ORIENT, "cells": cells},
              open("glyphsheet/paper_layout.json", "w"), ensure_ascii=False, indent=1)
    print(f"glyphsheet/paper.html, paper_layout.json: {len(cells)} writing areas")
    if args.pdf:
        import subprocess
        chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--print-to-pdf=glyphsheet/holograph_字形表.pdf", "file://" + os.path.abspath("glyphsheet/paper.html")],
                       check=True, capture_output=True)
        print("glyphsheet/holograph_字形表.pdf")


# ------------------------------------------------------------------ reading a photo or scan
PX = 12.0          # pixels per mm after rectification


def find_fiducials(gray):
    """Centres of the four corner squares (TL, TR, BL, BR) in image pixels, using the extra
    orientation square to fix rotation."""
    import cv2
    import numpy as np
    h, w = gray.shape
    err = None
    # the threshold window must be several times the corner square, or the square comes out hollow;
    # its size in pixels depends on the photo, so try a few windows
    for block in (151, 251, 51, 401):
        try:
            return _find_fiducials(gray, block)
        except RuntimeError as e:
            err = e
    raise err


def _find_fiducials(gray, block):
    import cv2
    import numpy as np
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 25)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(bw, 8)
    cand = []
    for i in range(1, n):
        x, y, bw_, bh, area = stats[i]
        if area < 30 or bw_ < 5 or bh < 5:
            continue
        fill = area / float(bw_ * bh)
        ratio = bw_ / float(bh)
        if fill > 0.75 and 0.6 < ratio < 1.6:
            cand.append((area, cent[i][0], cent[i][1]))
    if len(cand) < 5:
        raise RuntimeError(f"found {len(cand)} solid squares; need the 4 corner marks and the small one")
    cand.sort(reverse=True)
    big = cand[:8]
    # the four corner squares: among the largest solid squares, the 4 that span the largest quadrilateral
    import itertools
    best, best_a = None, -1
    for quad in itertools.combinations(big, 4):
        pts = np.array([[q[1], q[2]] for q in quad], np.float32)
        hull = cv2.convexHull(pts)
        if len(hull) != 4:
            continue
        a = cv2.contourArea(hull)
        sizes = [q[0] for q in quad]
        if max(sizes) > 2.5 * min(sizes):
            continue
        if a > best_a:
            best, best_a = quad, a
    if best is None:
        raise RuntimeError("could not find the four corner marks")
    pts = np.array([[q[1], q[2]] for q in best], np.float64)
    size = np.sqrt(np.median([q[0] for q in best]))
    small = [c for c in cand if c not in best and c[0] < 0.6 * size ** 2 and c[0] > 0.08 * size ** 2]
    # the orientation square sits ~7 mm (~1.2 corner-square sides) from the top-left corner square
    d = [(min(np.hypot(pts[:, 0] - s[1], pts[:, 1] - s[2])), s) for s in small]
    d = [x for x in d if x[0] < 2.2 * size]
    if not d:
        raise RuntimeError("could not find the orientation mark next to the top-left corner")
    o = min(d, key=lambda x: x[0])[1]
    tl = int(np.argmin(np.hypot(pts[:, 0] - o[1], pts[:, 1] - o[2])))
    # order the others around the hull: TL -> TR is the direction towards the orientation mark
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    order = list(np.argsort(ang))                 # counter-clockwise in image coordinates (y down: clockwise on screen)
    k = order.index(tl)
    ring = [order[(k + j) % 4] for j in range(4)]  # TL, next, opposite, previous
    v_o = np.array([o[1], o[2]]) - pts[tl]
    nxt, prv = pts[ring[1]] - pts[tl], pts[ring[3]] - pts[tl]
    if abs(np.dot(v_o, nxt) / np.linalg.norm(nxt)) > abs(np.dot(v_o, prv) / np.linalg.norm(prv)):
        tr, bl = ring[1], ring[3]
    else:
        tr, bl = ring[3], ring[1]
    br = ring[2]
    return pts[[tl, tr, bl, br]]


def rectify(img_path):
    """-> grayscale page at PX px/mm, A4 aligned."""
    import cv2
    import numpy as np
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {img_path}")
    scale = 2600.0 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=min(scale, 1.0), fy=min(scale, 1.0), interpolation=cv2.INTER_AREA)
    k = small.shape[1] / img.shape[1]
    gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    src = find_fiducials(gray_s) / k
    dst = np.array(FID, np.float64) * PX
    Hm = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    page = cv2.warpPerspective(img, Hm, (int(PAGE_W * PX), int(PAGE_H * PX)), flags=cv2.INTER_LINEAR,
                               borderValue=(255, 255, 255))
    return page


def ink_mask(page_bgr):
    """Dark pen ink only: the light guides and paper shading are removed by a local threshold plus
    an absolute darkness and low-saturation-blue test."""
    import cv2
    import numpy as np
    g = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.medianBlur(g.astype(np.uint8), 41).astype(np.float32)          # paper brightness
    norm = np.clip(g / np.maximum(bg, 1) * 255, 0, 255)
    m = (norm < 150).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 12
    return keep[lab]


def thin(mask):
    """Zhang-Suen thinning (numpy) -> 1-pixel skeleton."""
    import numpy as np
    im = mask.astype(np.uint8).copy()
    im = np.pad(im, 1)
    while True:
        changed = False
        for step in (0, 1):
            P = im
            p2, p3, p4 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:]
            p5, p6, p7 = P[2:, 2:], P[2:, 1:-1], P[2:, :-2]
            p8, p9 = P[1:-1, :-2], P[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9]
            B = sum(x.astype(np.int32) for x in nb)
            A = sum(((nb[i] == 0) & (nb[(i + 1) % 8] == 1)).astype(np.int32) for i in range(8))
            c = P[1:-1, 1:-1] == 1
            if step == 0:
                cond = c & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = c & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if cond.any():
                im[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return im[1:-1, 1:-1].astype(bool)


def trace(skel, min_len=3):
    """Skeleton -> polylines [(N, 2) x, y] between end points / junctions; loops traced from any
    leftover pixel. Strokes are returned left to right."""
    import numpy as np
    ys, xs = np.nonzero(skel)
    pix = set(zip(ys.tolist(), xs.tolist()))
    N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def nbrs(p):
        """4-neighbours, plus diagonal ones not already reachable through a shared 4-neighbour,
        so a staircase of a thinned diagonal is a simple chain (degree 2), not a row of junctions."""
        out = []
        for dy, dx in N8:
            q = (p[0] + dy, p[1] + dx)
            if q not in pix:
                continue
            if dy and dx and ((p[0] + dy, p[1]) in pix or (p[0], p[1] + dx) in pix):
                continue
            out.append(q)
        return out
    deg = {p: len(nbrs(p)) for p in pix}
    nodes = {p for p, d in deg.items() if d != 2}
    used = set()                       # visited edges (pairs)
    out = []

    def walk(a, b):
        path = [a, b]
        used.add((a, b)); used.add((b, a))
        prev, cur = a, b
        while cur not in nodes:
            nx = [q for q in nbrs(cur) if q != prev and (cur, q) not in used]
            if not nx:
                break
            # prefer 4-neighbours (avoid diagonal shortcuts)
            nx.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))
            q = nx[0]
            used.add((cur, q)); used.add((q, cur))
            prev, cur = cur, q
            path.append(cur)
            if cur == a:
                break
        return path
    for a in sorted(nodes):
        for b in nbrs(a):
            if (a, b) not in used:
                out.append(walk(a, b))
    for p in sorted(pix):                       # pure loops (e.g. "0", "o")
        for b in nbrs(p):
            if (p, b) not in used:
                nodes.add(p)
                out.append(walk(p, b))
                nodes.discard(p)
    strokes = []
    for path in out:
        a = np.array([[x, y] for y, x in path], np.float64)
        if len(a) >= min_len or (len(a) >= 1 and deg.get(path[0], 0) == 0):
            strokes.append(a)
    for p, d in deg.items():                    # isolated dots
        if d == 0:
            strokes.append(np.array([[p[1], p[0]]], np.float64))
    strokes = merge_through_junctions(strokes)
    strokes.sort(key=lambda s: s[:, 0].min())
    return [smooth(s) for s in strokes]


def merge_through_junctions(strokes, tol=2.5):
    """Join pieces that meet end to end with nearly the same direction (a junction of thinning),
    so a crossing stroke stays one stroke."""
    import math
    from collections import defaultdict, deque
    import numpy as np

    S = [s for s in strokes]
    n = len(S)
    alive = [True] * n
    cell = max(float(tol), 1e-6)
    grid = defaultdict(set)
    end_cells = [None] * n

    def _cell(pt):
        return (int(math.floor(pt[0] / cell)), int(math.floor(pt[1] / cell)))

    def _register(idx):
        if len(S[idx]) < 3:
            end_cells[idx] = None
            return
        c0 = _cell(S[idx][0])
        c1 = _cell(S[idx][-1])
        end_cells[idx] = (c0, c1)
        grid[c0].add(idx)
        grid[c1].add(idx)

    def _unregister(idx):
        pair = end_cells[idx]
        if pair is None:
            return
        for c in pair:
            bucket = grid.get(c)
            if bucket is not None:
                bucket.discard(idx)
        end_cells[idx] = None

    for i in range(n):
        _register(i)

    queue = deque(i for i in range(n) if len(S[i]) >= 3)
    while queue:
        i = queue.popleft()
        if not alive[i] or len(S[i]) < 3:
            continue
        merged = False
        for _, si in ((0, S[i][::-1]), (1, S[i])):
            cx, cy = _cell(si[-1])
            cands = set()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    cands.update(grid.get((cx + dx, cy + dy), ()))
            for j in sorted(cands):
                if j == i or not alive[j] or len(S[j]) < 3:
                    continue
                for _, sj in ((0, S[j]), (1, S[j][::-1])):
                    if np.hypot(*(si[-1] - sj[0])) > tol:
                        continue
                    d1 = si[-1] - si[max(0, len(si) - 6)]
                    d2 = sj[min(len(sj) - 1, 5)] - sj[0]
                    n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
                    if n1 < 1e-6 or n2 < 1e-6 or np.dot(d1, d2) / (n1 * n2) < 0.85:
                        continue
                    _unregister(i)
                    _unregister(j)
                    S[i] = np.concatenate([si, sj[1:]])
                    alive[j] = False
                    _register(i)
                    queue.append(i)
                    merged = True
                    break
                if merged:
                    break
            if merged:
                break
    return [S[i] for i in range(n) if alive[i]]


def smooth(s, step=2.0):
    """Resample at ~step px and smooth lightly."""
    import numpy as np
    if len(s) < 3:
        return s
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]
    n = max(2, int(d[-1] / step) + 1)
    t = np.linspace(0, d[-1], n)
    r = np.stack([np.interp(t, d, s[:, 0]), np.interp(t, d, s[:, 1])], 1)
    if len(r) >= 5:
        k = np.array([1, 2, 3, 2, 1], np.float64) / 9
        r[2:-2, 0] = np.convolve(r[:, 0], k, "valid")
        r[2:-2, 1] = np.convolve(r[:, 1], k, "valid")
    return r


def read_page(page_bgr, inset=0.7):
    """-> export documents {key: doc} in the online sheet's format."""
    import numpy as np
    cells, _, _ = layout()
    ink = ink_mask(page_bgr)
    docs = {}
    for c in cells:
        ins = inset if c["kind"] == "box" else 0.5
        x0, y0 = int((c["x"] + ins) * PX), int((c["y"] + ins) * PX)
        x1, y1 = int((c["x"] + c["w"] - ins) * PX), int((c["y"] + c["h"] - ins) * PX)
        if c["kind"] == "line":         # natural writing may stick out of its band a little
            y0, y1 = int((c["y"] - 2.0) * PX), int((c["y"] + c["h"] + 2.0) * PX)
        m = ink[y0:y1, x0:x1]
        if m.sum() < 25:
            continue
        S = trace(thin(m))
        if not S:
            continue
        u = (c["w"] if c["kind"] == "box" else c["h"]) * PX      # box side / band height, like the online sheet
        oy = 0.0 if c["kind"] == "box" else 2.0 * PX
        strokes = [[[round(float(x) / u, 4), round((float(y) - oy) / u, 4), 0] for x, y in s] for s in S]
        d = docs.setdefault(c["key"], {"key": c["key"], "part": c["part"], "kind": c["kind"], "text": c["text"],
                                       "latex": c["latex"], "samples": []})
        d["samples"].append({"strokes": strokes, "w": int(c["w"] * PX), "h": int(c["h"] * PX), "pointer": "paper", "at": 0})
    return docs


def read(args):
    import cv2
    page = rectify(args.image)
    os.makedirs("runs/p3", exist_ok=True)
    cv2.imwrite(f"runs/p3/paper_rectified_{args.name}.jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 85])
    docs = read_page(page)
    d = os.path.join(args.out, args.name, "p3")
    os.makedirs(d, exist_ok=True)
    for k, doc in docs.items():
        json.dump(doc, open(os.path.join(d, k + ".json"), "w"), ensure_ascii=False)
    cells, _, _ = layout()
    empty = [c["key"] + (f"#{c['sample']}" if c["sample"] else "") for c in cells
             if c["key"] not in docs or len(docs[c["key"]]["samples"]) <= c["sample"]]
    print(f"{len(docs)} items read -> {d}; rectified page runs/p3/paper_rectified_{args.name}.jpg; "
          f"empty: {', '.join(empty) if empty else 'none'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sheet", "read"])
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--image")
    ap.add_argument("--name", default="me")
    ap.add_argument("--out", default="data/p3/export")
    args = ap.parse_args()
    {"sheet": sheet, "read": read}[args.cmd](args)


if __name__ == "__main__":
    main()
