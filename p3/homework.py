"""P3: harvest the user's own characters from their past homework (PDFs written on an iPad, ink
kept as one filled outline per stroke, in writing order, on a ruled-paper template).

  extract  (CPU, parallel) every page: dark filled paths -> stroke outlines -> centre lines
           (p3.paper_pdf.centre_line_pairs, in mm); the template's ruling lines are kept too.
           -> data/p3/me/hw_pages.pkl
  harvest  (GPU) strokes are grouped into the rows between ruling lines; each row is split by
           the recogniser-guided DP of B2 without a transcript: every span takes the best class,
           with the same width prior. Only confident characters are kept (top-1, p >= --keep-p).
           -> data/p3/me/hw_chars.pkl {char: [{"strokes", "file", "page", "row", "p"}]},
              runs/p3/hw_report.json, runs/p3/hw_sample.png

  python -m p3.homework extract --pdfs data/p3/me/homework --procs 64
  python -m p3.homework harvest
"""
import argparse
import glob
import json
import os
import pickle
from collections import Counter, defaultdict

import numpy as np

PT_MM = 25.4 / 72.0


def _lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] if c and len(c) >= 3 else (c[0] if c else 1.0)


def _flatten(items):
    """path items -> [[(x, y), ...] per sub-path] in pt (curves sampled)"""
    subs, cur, last = [], [], None
    for it in items:
        kind = it[0]
        if kind == "re":
            r = it[1]
            subs.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)])
            continue
        if kind == "qu":
            q = it[1]
            subs.append([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)])
            continue
        p0 = it[1]
        if last is None or abs(p0.x - last.x) + abs(p0.y - last.y) > 1e-3:
            if len(cur) > 1:
                subs.append(cur)
            cur = [(p0.x, p0.y)]
        if kind == "l":
            cur.append((it[2].x, it[2].y))
            last = it[2]
        elif kind == "c":
            a, b, c, e = (np.array([v.x, v.y]) for v in it[1:5])
            for t in (0.25, 0.5, 0.75, 1.0):
                cur.append(tuple((1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * c + t ** 3 * e))
            last = it[4]
    if len(cur) > 1:
        subs.append(cur)
    return subs


def page_paths(pg, with_lines=False):
    """-> (ink polygons in mm [[ring (N, 2)], ...] in drawing order, ruling-line y positions in mm)
    with_lines: also (ink drawn as stroked paths, already centre lines in mm [(N, 2)], ruling x range).

    Ink is any filled path darker than mid-grey (black, blue, red ... pens; luminance < 0.6),
    opaque (highlighters are translucent) and not page-sized (backgrounds). Apps that export
    strokes as stroked paths (no fill) give centre lines directly. Ruling lines: long horizontal
    straight segments, stroked or as thin filled rectangles, in any colour."""
    ink, rules, lines, rx = [], [], [], []
    W, H = pg.rect.width, pg.rect.height
    for d in pg.get_drawings():
        fill, col = d.get("fill"), d.get("color")
        its = d["items"]
        # ruling lines
        is_rule = False
        for it in its:
            if it[0] == "l" and abs(it[1].y - it[2].y) < 0.5 and abs(it[2].x - it[1].x) > 100:
                rules.append(it[1].y * PT_MM)
                rx.append((min(it[1].x, it[2].x) * PT_MM, max(it[1].x, it[2].x) * PT_MM))
                is_rule = True
            elif it[0] == "re" and it[1].height < 1.2 and it[1].width > 100 and fill is not None:
                rules.append((it[1].y0 + it[1].y1) / 2 * PT_MM)
                rx.append((it[1].x0 * PT_MM, it[1].x1 * PT_MM))
                is_rule = True
        if is_rule:
            continue
        opaque = (d.get("fill_opacity") or 1.0) >= 0.6 if fill is not None else (d.get("stroke_opacity") or 1.0) >= 0.6
        r = d["rect"]
        if r.width * r.height > 0.3 * W * H or not opaque:
            continue
        if d["type"] == "s" or fill is None:
            if col is None or _lum(col) >= 0.6 or not (0.15 <= (d.get("width") or 1.0) <= 5.0):
                continue
            for sub in _flatten(its):
                q = np.array(sub) * PT_MM
                if len(q) >= 2 and np.hypot(*np.ptp(q, 0)) > 0.2:
                    lines.append(q)
            continue
        if _lum(fill) >= 0.6:                                         # paper, template, light marks
            continue
        rings = [np.array(sub) * PT_MM for sub in _flatten(its) if len(sub) > 2]
        if rings:
            ink.append(rings)
    rules = sorted(set(round(y, 2) for y in rules))
    if with_lines:
        # every column's left end (a template may have several ruled columns), and the right end
        starts = sorted({round(a, 1) for a, _ in rx})
        rng_x = {"x0s": starts, "x1": float(max(b for _, b in rx))} if rx else None
        return ink, rules, lines, rng_x
    return ink, rules


def _area(r):
    return 0.5 * abs(np.dot(r[:, 0], np.roll(r[:, 1], 1)) - np.dot(r[:, 1], np.roll(r[:, 0], 1)))


def split_rings(rings):
    """One fill may hold several strokes (P11: some apps put a word or a whole row into one path):
    every outer ring with the rings inside it (the holes of loops) is one stroke; one ring per fill
    (PencilKit, GoodNotes) is unchanged."""
    if len(rings) <= 1:
        return [rings]
    box = [(r[:, 0].min(), r[:, 1].min(), r[:, 0].max(), r[:, 1].max()) for r in rings]
    order = sorted(range(len(rings)), key=lambda i: -_area(rings[i]))
    groups, owner = [], {}
    for i in order:
        x0, y0, x1, y1 = box[i]
        host = None
        for g, j in enumerate(k[0] for k in groups):
            a0, b0, a1, b1 = box[j]
            if a0 - 1e-3 <= x0 and b0 - 1e-3 <= y0 and x1 <= a1 + 1e-3 and y1 <= b1 + 1e-3 and _area(rings[i]) < _area(rings[j]):
                host = g
                break
        if host is None:
            groups.append([i])
        else:
            groups[host].append(i)
    groups.sort(key=lambda g: min(g))            # drawing order of the outer rings
    return [[rings[i] for i in sorted(g)] for g in groups]


def raster_ink(pg, px_mm=12.0):
    """P11: ink exported as pictures (no vector strokes on the page): dark pixels of the page's
    images, thinned and traced (p3.paper, as for photos); strokes left to right, no pen order"""
    import fitz
    from p3.paper import thin, trace
    if not pg.get_images():
        return []
    pix = pg.get_pixmap(matrix=fitz.Matrix(px_mm / (72 / 25.4), px_mm / (72 / 25.4)), colorspace=fitz.csRGB)
    im = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].astype(np.float32) / 255
    lum = 0.2126 * im[..., 0] + 0.7152 * im[..., 1] + 0.0722 * im[..., 2]
    sat = im.max(-1) - im.min(-1)
    m = (lum < 0.45) | ((lum < 0.6) & (sat > 0.25))             # dark ink, or a coloured pen
    out = []
    for s in trace(thin(m)):
        q = np.asarray(s, np.float64) / px_mm
        if len(q) >= 2 and np.hypot(*np.ptp(q, 0)) > 0.3:
            out.append(q)
    return out


def _capsule_chain_centerline(rings, tol_mm=0.25, max_ring_mm=3.5):
    """Many iPad note apps (e.g. GoodNotes/Notability fountain pen) export each pen stroke as ONE
    filled drawing containing an ordered chain of overlapping small capsule polygons along the pen
    trajectory. Reconstruct the stroke centerline directly from the ordered ring centroids."""
    if len(rings) < 2:
        return None
    spans = [max(float(np.ptp(r[:, 0])), float(np.ptp(r[:, 1]))) for r in rings]
    if float(np.median(spans)) > max_ring_mm:
        return None
    boxes = [(float(r[:, 0].min()), float(r[:, 1].min()), float(r[:, 0].max()), float(r[:, 1].max())) for r in rings]
    for (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) in zip(boxes[:-1], boxes[1:]):
        if not (ax0 <= bx1 + tol_mm and bx0 <= ax1 + tol_mm and ay0 <= by1 + tol_mm and by0 <= ay1 + tol_mm):
            return None
    cs = np.array([r.mean(0) for r in rings], dtype=np.float64)
    u0 = cs[0] - cs[1]
    n0 = float(np.hypot(*u0))
    if n0 > 1e-4:
        u0 = u0 / n0
        ext0 = max(0.0, float(((rings[0] - cs[0]) @ u0).max()) - 0.15)
        p_start = cs[0] + ext0 * u0
    else:
        p_start = cs[0]
    u1 = cs[-1] - cs[-2]
    n1 = float(np.hypot(*u1))
    if n1 > 1e-4:
        u1 = u1 / n1
        ext1 = max(0.0, float(((rings[-1] - cs[-1]) @ u1).max()) - 0.15)
        p_end = cs[-1] + ext1 * u1
    else:
        p_end = cs[-1]
    raw = np.vstack([p_start[None], cs, p_end[None]])
    kept = [raw[0]]
    for pt in raw[1:-1]:
        if float(np.hypot(*(pt - kept[-1]))) >= 0.05:
            kept.append(pt)
    if float(np.hypot(*(raw[-1] - kept[-1]))) >= 0.05 or len(kept) == 1:
        kept.append(raw[-1])
    return np.array(kept, dtype=np.float64)


def _extract_one(args):
    import fitz
    from p3.paper_pdf import centre_line_pairs
    path, pno = args
    pg = fitz.open(path)[pno]
    ink, rules, lines, rule_x = page_paths(pg, with_lines=True)
    strokes = []
    for fill in ink:
        cl = _capsule_chain_centerline(fill)
        if cl is not None:
            strokes.append(cl)
            continue
        if len(fill) == 1 and float(np.hypot(*np.ptp(fill[0], 0))) < 0.8:
            strokes.append(fill[0].mean(0)[None])
            continue
        for rings in split_rings(fill):
            c = centre_line_pairs(rings)
            if c:
                strokes.append(c[0])
    strokes += lines              # apps that export ink as stroked paths (order: after the filled ones)
    if not strokes:
        strokes = raster_ink(pg)
    return {"file": os.path.basename(path), "page": pno, "size_mm": (pg.rect.width * PT_MM, pg.rect.height * PT_MM),
            "rules": rules, "rule_x": rule_x, "strokes": strokes}


def extract(args):
    import fitz
    from multiprocessing import Pool
    jobs = []
    for p in sorted(glob.glob(os.path.join(args.pdfs, "*.pdf"))):
        jobs += [(p, i) for i in range(fitz.open(p).page_count)]
    pages = []
    with Pool(args.procs) as pool:
        for k, r in enumerate(pool.imap_unordered(_extract_one, jobs, chunksize=1)):
            pages.append(r)
            if k % 20 == 0:
                print(f"{k + 1}/{len(jobs)} pages", flush=True)
    pages.sort(key=lambda r: (r["file"], r["page"]))
    pickle.dump(pages, open(args.out_pages, "wb"))
    print(f"{len(pages)} pages, {sum(len(p['strokes']) for p in pages)} strokes -> {args.out_pages}")


def rows_of(page):
    """Strokes grouped by the ruled row their centre falls in (writing order kept)."""
    rules = np.array(page["rules"])
    sp = float(np.median(np.diff(rules))) if len(rules) >= 2 else 0.0
    if len(rules) < 2 or sp < 6.5:
        rules = free_rows(page["strokes"])
    rows = defaultdict(list)
    for s in page["strokes"]:
        cy = (s[:, 1].min() + s[:, 1].max()) / 2
        r = int(np.searchsorted(rules, cy))
        rows[r].append(s)
    return rows


def row_rule_start(page, x):
    """Left end of the ruled column a row starting at x is written in."""
    rx = page.get("rule_x")
    starts = rx["x0s"] if isinstance(rx, dict) else [20 * PT_MM]
    left = [a for a in starts if a <= x + 2.0]
    return max(left) if left else min(starts)


def fix_rules(pages_pkl):
    """Re-read only the ruling lines of every page (fast) into an existing pages.pkl."""
    import fitz
    pages = pickle.load(open(pages_pkl, "rb"))
    src = open(os.path.join(os.path.dirname(pages_pkl), "source.txt")).read().strip()
    for pg in pages:
        _, _, _, rx = page_paths(fitz.open(os.path.join(src, pg["file"]))[pg["page"]], with_lines=True)
        pg["rule_x"] = rx
    pickle.dump(pages, open(pages_pkl, "wb"))
    print("rulings re-read for", len(pages), "pages")


def free_rows(strokes):
    """Row boundaries (mm) for a page without ruling lines: valleys of the horizontal ink
    profile, where the profile is built from the strokes' vertical extents (tall strokes such
    as fraction bars or brackets spanning rows count little)."""
    if not strokes:
        return np.array([0.0, 1.0])
    ext = np.array([(s[:, 1].min(), s[:, 1].max()) for s in strokes])
    h = np.clip(ext[:, 1] - ext[:, 0], 0.3, None)
    typ = float(np.median(h[h > 0.8])) if (h > 0.8).any() else 3.0
    y0, y1 = ext[:, 0].min() - 1, ext[:, 1].max() + 1
    ys = np.arange(y0, y1, 0.1)
    prof = np.zeros(len(ys))
    for (a, b), hh in zip(ext, h):
        w = 1.0 if hh <= 2.5 * typ else 0.15
        prof[(ys >= a) & (ys <= b)] += w
    k = max(3, int(0.5 * typ / 0.1))
    prof = np.convolve(prof, np.ones(k) / k, "same")
    # rows = peaks of the profile at least one character height apart; cut at the lowest point
    # between two neighbouring peaks when it is clearly lower than both
    sep = max(3, int(1.0 * typ / 0.1))
    peaks = []
    for i in np.argsort(-prof):
        if prof[i] < 0.1 * prof.max():
            break
        if all(abs(i - j) >= sep for j in peaks):
            peaks.append(i)
    peaks.sort()
    cut = [y0]
    for p0, p1 in zip(peaks[:-1], peaks[1:]):
        m = p0 + int(np.argmin(prof[p0:p1 + 1]))
        if prof[m] < 0.45 * min(prof[p0], prof[p1]):
            cut.append(ys[m])
    cut.append(y1)
    return np.array(cut)


def row_path(S, model, cls_kind, kinds, args):
    """Cut one row of strokes into characters: candidate spans of primitives, read by the
    recogniser, DP over the number of characters (each costs a constant) with a geometric prior
    on each span's width for its best class's kind. Returns (path of span indices, candidate
    record, best class per span, log-probabilities per span), or None."""
    import torch
    import torch.nn.functional as F
    from bench.b2_text import EXP_W, _candidates
    fake = {"writer": "u", "page": 0, "split": "hw", "strokes": S,
            "lines": [{"strokes": list(range(len(S))), "text": "x" * 1}]}
    # _candidates needs len(text) <= number of primitives; use 1 so it never skips the row
    _, _, res = _candidates((fake, args.max_merge))
    if not res:
        return None
    rr = res[0]
    dev = next(model.parameters()).device
    with torch.no_grad():
        lp = torch.cat([F.log_softmax(model(torch.from_numpy(rr["imgs"][a:a + 4096]).to(dev)).float(), 1)
                        for a in range(0, len(rr["imgs"]), 4096)]).cpu().numpy()
    geo = rr["geo"]
    best = lp.argmax(1)
    span_cost = np.empty(len(rr["spans"]))
    for s in range(len(rr["spans"])):
        mu, sd = EXP_W[kinds[cls_kind[best[s]]]]
        span_cost[s] = -lp[s, best[s]] + args.w_geo * (((geo[s, 0] - mu) / (2 * sd)) ** 2 + 20 * geo[s, 2])
    M = len(rr["prims"])
    by_end = defaultdict(list)
    for s, (i, j) in enumerate(rr["spans"]):
        by_end[j].append((i, s))
    D = np.full(M + 1, np.inf)
    D[0] = 0.0
    arg = [None] * (M + 1)
    for j in range(1, M + 1):
        for i, s in by_end.get(j, ()):
            v = D[i] + span_cost[s] + args.char_cost
            if v < D[j]:
                D[j], arg[j] = v, (i, s)
    if not np.isfinite(D[M]):
        return None
    path, j = [], M
    while j > 0:
        i, s = arg[j]
        path.append(s)
        j = i
    return path[::-1], rr, best, lp


def harvest(args):
    import torch
    import torch.nn.functional as F
    from bench.b2_pot import load_recog
    from bench.b2_text import EXP_W, _candidates, _dp
    pages = pickle.load(open(args.pages, "rb"))
    model, cls = load_recog(args.recog)
    classes = sorted(cls, key=cls.get)
    out = defaultdict(list)
    n_rows = n_spans = 0
    kinds = ("cjk", "digit", "latin", "punct")

    def kind_of(c):
        if "一" <= c <= "鿿":
            return "cjk"
        if c.isascii() and c.isdigit():
            return "digit"
        if c.isascii() and c.isalpha():
            return "latin"
        return "punct"
    cls_kind = np.array([kinds.index(kind_of(c)) for c in classes])
    for pi, page in enumerate(pages):
        for r, S in sorted(rows_of(page).items()):
            if len(S) < 2:
                continue
            rp = row_path(S, model, cls_kind, kinds, args)
            if rp is None:
                continue
            path, rr, best, lp = rp
            n_rows += 1
            for s in path:
                n_spans += 1
                c = classes[best[s]]
                p = float(np.exp(lp[s, best[s]]))
                if p < args.keep_p:
                    continue
                i, j = rr["spans"][s]
                a, b = rr["prims"][i][0], rr["prims"][j - 1][1]
                out[c].append({"strokes": S[a:b], "file": page["file"], "page": page["page"], "row": r, "p": p})
        if pi % 25 == 0:
            print(f"{pi + 1}/{len(pages)} pages, {sum(len(v) for v in out.values())} confident characters", flush=True)
    pickle.dump(dict(out), open(args.out_chars, "wb"))
    zh = {c: len(v) for c, v in out.items() if kind_of(c) == "cjk"}
    other = {c: len(v) for c, v in out.items() if kind_of(c) != "cjk"}
    rep = {"rows": n_rows, "spans": n_spans, "confident": sum(len(v) for v in out.values()),
           "chinese_distinct": len(zh), "chinese_samples": sum(zh.values()),
           "chinese_top": Counter(zh).most_common(60), "other": Counter(other).most_common(80)}
    # coverage of running text by the harvested characters (CASIA text frequencies, as in the plan)
    if args.freq and os.path.exists(args.freq):
        freq = json.load(open(args.freq))
        tot = sum(freq.values())
        rep["coverage"] = {k: sum(n for c, n in freq.items() if zh.get(c, 0) >= k) / tot for k in (1, 2, 3)}
        rep["missing_frequent"] = [c for c, _ in sorted(freq.items(), key=lambda x: -x[1]) if c not in zh][:150]
    stem = os.path.splitext(args.out_chars)[0]
    json.dump(rep, open(stem + "_report.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("chinese_top", "other", "missing_frequent")}, ensure_ascii=False))
    print("top Chinese:", " ".join(f"{c}{n}" for c, n in rep["chinese_top"][:40]))
    print("other:", " ".join(f"{c}{n}" for c, n in rep["other"][:50]))
    if "missing_frequent" in rep:
        print("most frequent characters not found:", "".join(rep["missing_frequent"][:100]))
    sample_sheet(out, stem + "_sample.png")


def sample_sheet(out, path, n=120):
    from PIL import Image
    from bench.b1_cross import render
    zh = sorted((c for c in out if "一" <= c <= "鿿"), key=lambda c: -len(out[c]))[:n]
    tiles = []
    for c in zh:
        tiles.append(np.concatenate([render(g["strokes"], size=64, width=2) for g in out[c][:3]]
                                    + [np.full((64, 64), 255, np.uint8)] * (3 - min(3, len(out[c]))), 1))
    cols = 6
    rows = [np.concatenate(tiles[i:i + cols] + [np.full_like(tiles[0], 255)] * (cols - len(tiles[i:i + cols])), 1)
            for i in range(0, len(tiles), cols)]
    Image.fromarray(np.concatenate(rows, 0)).save(path)


def style(args):
    """Page style of the homework: every row is segmented as in harvest (all spans, not only the
    confident ones, so gaps are real), turned into rows like chars_aligned and summarised with
    p2.user.page_style; plus ruled-paper metrics (Chinese height and bottom relative to the
    ruling, row start relative to the ruling's left end)."""
    import torch
    import torch.nn.functional as F
    from bench.b2_pot import load_recog
    from bench.b2_text import EXP_W, _candidates, char_features
    from p2.user import page_style
    pages = pickle.load(open(args.pages, "rb"))
    model, cls = load_recog(args.recog)
    classes = sorted(cls, key=cls.get)

    def kind_of(c):
        if "一" <= c <= "鿿":
            return "cjk"
        if c.isascii() and c.isdigit():
            return "digit"
        if c.isascii() and c.isalpha():
            return "latin"
        return "punct"
    kinds = ("cjk", "digit", "latin", "punct")
    cls_kind = np.array([kinds.index(kind_of(c)) for c in classes])
    recs, ruled = [], []
    dev = next(model.parameters()).device
    for pi, page in enumerate(pages):
        rules = np.array(page["rules"])
        spacing = float(np.median(np.diff(rules))) if len(rules) > 2 else np.nan
        if len(rules) < 2 or (np.isfinite(spacing) and spacing < 6.5):   # unruled or dense square grid: rows from ink
            spacing = np.nan
            rules = free_rows(page["strokes"])
        for r, S in sorted(rows_of(page).items()):
            if len(S) < 3 or not (0 < r < len(rules)):
                continue
            fake = {"writer": "u", "page": 0, "split": "hw", "strokes": S, "lines": [{"strokes": list(range(len(S))), "text": "x"}]}
            _, _, res = _candidates((fake, args.max_merge))
            if not res:
                continue
            rr = res[0]
            with torch.no_grad():
                lp = torch.cat([F.log_softmax(model(torch.from_numpy(rr["imgs"][a:a + 4096]).to(dev)).float(), 1)
                                for a in range(0, len(rr["imgs"]), 4096)]).cpu().numpy()
            best = lp.argmax(1)
            geo = rr["geo"]
            cost = np.array([-lp[s, best[s]] + args.w_geo * (((geo[s, 0] - EXP_W[kinds[cls_kind[best[s]]]][0]) /
                             (2 * EXP_W[kinds[cls_kind[best[s]]]][1])) ** 2 + 20 * geo[s, 2]) for s in range(len(rr["spans"]))])
            M = len(rr["prims"])
            by_end = defaultdict(list)
            for s, (i, j) in enumerate(rr["spans"]):
                by_end[j].append((i, s))
            D = np.full(M + 1, np.inf)
            D[0] = 0.0
            arg = [None] * (M + 1)
            for j in range(1, M + 1):
                for i, s in by_end.get(j, ()):
                    v = D[i] + cost[s] + args.char_cost
                    if v < D[j]:
                        D[j], arg[j] = v, (i, s)
            if not np.isfinite(D[M]):
                continue
            path, j = [], M
            while j > 0:
                i, s = arg[j]
                path.append(s)
                j = i
            row = []
            for k, s in enumerate(path[::-1]):
                i, j = rr["spans"][s]
                a, b = rr["prims"][i][0], rr["prims"][j - 1][1]
                c = classes[best[s]]
                p = float(np.exp(lp[s, best[s]]))
                f = char_features(S[a:b])
                f.update(page=pi, line=r, pos=k, ch=c, kind=kind_of(c), top1=p >= 0.9, logp=float(lp[s, best[s]]))
                row.append(f)
            recs += row
            zh = [x for x in row if x["kind"] == "cjk" and x["top1"]]
            if zh and np.isfinite(spacing):
                rule_below = rules[r]
                ruled.append({"hc_over_spacing": float(np.median([x["h"] for x in zh])) / spacing,
                              "bottom_above_rule": float(rule_below - np.median([x["y1"] for x in zh])) / spacing,
                              "start_mm": float(min(x["x0"] for x in row)), "spacing_mm": spacing,
                              "rule_x0_mm": row_rule_start(page, min(x["x0"] for x in row))})
        if pi % 50 == 0:
            print(f"{pi + 1}/{len(pages)} pages", flush=True)
    st = page_style(recs, shrink=False)
    if len(ruled) >= 5:
        paper = {k: float(np.median([x[k] for x in ruled])) for k in ("hc_over_spacing", "bottom_above_rule", "spacing_mm")}
        paper["start_offset_mm"] = float(np.percentile([x["start_mm"] - x["rule_x0_mm"] for x in ruled], 25))
    else:                                        # no ruled pages: population-like habits
        paper = {"hc_over_spacing": 0.69, "bottom_above_rule": 0.07, "spacing_mm": float("nan"), "start_offset_mm": 2.3}
    paper["n_rows"] = len(ruled)
    zh_h = [r["h"] for r in recs if r["kind"] == "cjk" and r["top1"]]
    paper["hc_mm"] = float(np.median(zh_h)) if zh_h else float("nan")      # natural Chinese height on the page
    out = {"style": st, "paper": paper}
    pickle.dump({"style": st, "paper": paper, "rows": recs}, open(args.out_style, "wb"))
    print(json.dumps({"paper": paper, "style": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in st.items()}},
                     ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "harvest", "style"])
    ap.add_argument("--pdfs", default="data/p3/me/homework")
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--out-pages", default="data/p3/me/hw_pages.pkl")
    ap.add_argument("--pages", default="data/p3/me/hw_pages.pkl")
    ap.add_argument("--out-chars", default="data/p3/me/hw_chars.pkl")
    ap.add_argument("--recog", default="runs/b2/recog.pt")
    ap.add_argument("--max-merge", type=int, default=8)
    ap.add_argument("--w-geo", type=float, default=0.3)
    ap.add_argument("--char-cost", type=float, default=1.0)
    ap.add_argument("--keep-p", type=float, default=0.9)
    ap.add_argument("--freq", default="data/p3/casia_char_freq.json")
    ap.add_argument("--out-style", default="data/p3/me/hw_style.pkl")
    args = ap.parse_args()
    {"extract": extract, "harvest": harvest, "style": style}[args.cmd](args)


if __name__ == "__main__":
    main()
