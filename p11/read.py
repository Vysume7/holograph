"""P11: read filled collection sheets (p11.sheets / p11.paper) into the web sheet's export format
(one JSON per item, as p3.ingest reads), whichever way they were filled:

  pdf     written on the sheet PDF on a tablet (GoodNotes, Notability, Apple Notes/PencilKit, ...)
          and exported. Ink = every drawing on a page that is not on the blank sheet's page (PyMuPDF
          get_drawings, so app-specific PDF layouts do not matter): filled outlines (most apps) ->
          centre line (p3.paper_pdf.centre_line_pairs), stroked paths -> the path itself. The page
          is identified by its page code squares, so pages may be reordered or extra pages added.
  photo   photos or scans, one image per page, any order: p3.paper.rectify, the page code says
          which sheet and page it is, then p3.paper's ink reading per writing area.
  web     the web sheet's export (artifact db or the downloaded JSON file): copied as is.

  python3 -m p11.read pdf  --pdf filled.pdf --name alice
  python -m p11.read photo --images p1.jpg p2.jpg p3.jpg --name alice      # opencv
  python3 -m p11.read web  --json holograph_sheet.json --name alice
  -> data/p11/export/<name>/{meta.json, <key>.json}
"""
import argparse
import glob
import json
import os

import numpy as np

from p11.paper import CODE_S, CODE_STEP, CODE_X, CODE_Y, N_CODE, decode, layout
from p11.sheets import SHEETS
from p3.paper import PAGE_H, PAGE_W

OUT = "data/p11/export"


def _doc(c):
    return {"key": c["key"], "part": c["part"], "kind": c["kind"], "text": c["text"], "latex": c["latex"], "samples": []}


def save(name, sheet, docs, how, extra=None):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(d, "*.json")):
        os.remove(f)
    for k, doc in docs.items():
        json.dump(doc, open(os.path.join(d, k + ".json"), "w"), ensure_ascii=False)
    meta = {"sheet": sheet, "how": how, "n_items": len(docs), **(extra or {})}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), ensure_ascii=False, indent=1)
    need = {k for p in SHEETS[sheet]["parts"] for k in (f"{p['id']}-{i}" for i in range(len(p["items"])))}
    empty = sorted(need - set(docs))
    print(f"{name}: sheet {sheet}, {len(docs)} of {len(need)} items read ({how}) -> {d}"
          + (f"; empty: {' '.join(empty)}" if empty else ""), flush=True)
    return meta


# ------------------------------------------------------------------ PDF written on a tablet
def _paths(page):
    """drawings -> [(kind 'f' | 's', [polyline (N, 2) mm], stroke width mm, colours, rect)]"""
    k = PAGE_W / page.rect.width
    out = []
    for d in page.get_drawings():
        subs, cur, last = [], [], None
        for it in d["items"]:
            op = it[0]
            if op == "re":
                r = it[1]
                pts = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)]
                if cur:
                    subs.append(cur)
                subs.append(pts)
                cur, last = [], None
                continue
            if op == "qu":
                q = it[1]
                pts = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)]
                if cur:
                    subs.append(cur)
                subs.append(pts)
                cur, last = [], None
                continue
            p0 = (it[1].x, it[1].y)
            if last is None or abs(p0[0] - last[0]) + abs(p0[1] - last[1]) > 1e-3:
                if len(cur) > 1:
                    subs.append(cur)
                cur = [p0]
            if op == "l":
                cur.append((it[2].x, it[2].y))
            elif op == "c":
                P = np.array([[it[j].x, it[j].y] for j in range(1, 5)])
                for s in np.linspace(0.25, 1.0, 4):
                    q = (1 - s) ** 3 * P[0] + 3 * (1 - s) ** 2 * s * P[1] + 3 * (1 - s) * s ** 2 * P[2] + s ** 3 * P[3]
                    cur.append((float(q[0]), float(q[1])))
            last = cur[-1]
        if len(cur) > 1:
            subs.append(cur)
        subs = [np.asarray(s, np.float64) * k for s in subs if len(s) > 1]
        if not subs:
            continue
        kind = "f" if d.get("fill") is not None else "s"
        out.append((kind, subs, (d.get("width") or 0) * k, d.get("fill"), d.get("color"), d["rect"]))
    return out


def _box_mm(p):
    """bounding box of a drawing in sheet mm (the paths are already scaled to the page width)"""
    P = np.concatenate(p[1])
    return P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()


def _text_boxes_mm(page):
    """Bounding boxes of printed text spans on a blank sheet page, in sheet mm."""
    k = PAGE_W / page.rect.width
    out = []
    for blk in page.get_text("rawdict").get("blocks", []):
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                x0, y0, x1, y1 = sp["bbox"]
                out.append((x0 * k, y0 * k, x1 * k, y1 * k))
    return out


def _printed(paths, blank, blank_text=None, tol=0.35, text_tol=0.8):
    """which drawings of a filled page are the printed sheet itself. Compared in mm with a
    tolerance: apps that re-export the page (iOS Quartz) change the page size (A4 595 x 842 pt ->
    612 x 866 pt) and rewrite every path, so exact coordinates never match."""
    from collections import defaultdict
    grid = defaultdict(list)
    for q in blank:
        b = _box_mm(q)
        grid[(round(b[0]), round(b[1]))].append(b)
    out = []
    for q in paths:
        b = _box_mm(q)
        hit = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for c in grid.get((round(b[0]) + dx, round(b[1]) + dy), []):
                    if max(abs(u - v) for u, v in zip(b, c)) < tol:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                break
        if not hit and blank_text and q[0] == "f":
            hit = any(
                b[0] >= tb[0] - text_tol
                and b[1] >= tb[1] - text_tol
                and b[2] <= tb[2] + text_tol
                and b[3] <= tb[3] + text_tol
                for tb in blank_text
            )
        out.append(hit)
    return out


def _page_code(paths):
    """black squares at the page code positions (they are part of the printed sheet)"""
    bits = []
    for b in range(N_CODE):
        cx, cy = CODE_X + b * CODE_STEP, CODE_Y
        on = any(kd == "f" and fill is not None and max(fill) < 0.2 and
                 all(abs(v - w) < 0.8 for v, w in zip(((s[:, 0].min() + s[:, 0].max()) / 2, (s[:, 1].min() + s[:, 1].max()) / 2),
                                                       (cx, cy))) and abs(np.ptp(s[:, 0]) - CODE_S) < 0.8
                 for kd, subs, _, fill, _, _ in paths for s in subs)
        bits.append(int(on))
    return decode(bits)


def read_pdf(pdf, sheet=None):
    import fitz
    from p11.paper import PDF_NAME
    from p3.paper_pdf import assign, centre_line_pairs
    from p3.paper import smooth
    doc = fitz.open(pdf)
    given = sheet
    docs, found, n_strokes, n_out = {}, [], 0, 0
    blanks = {}
    for pi, page in enumerate(doc):
        paths = _paths(page)
        code = _page_code(paths)
        if code is None:
            if given is None or pi >= len(layout(given)):
                print(f"page {pi + 1}: no page code, skipped", flush=True)
                continue
            code = (given, pi)
        sh, pno = code
        sheet = sheet or sh
        if sh not in blanks:
            blanks[sh] = fitz.open(os.path.join("glyphsheet/p11", PDF_NAME[sh]))
        printed = _printed(paths, _paths(blanks[sh][pno]), _text_boxes_mm(blanks[sh][pno]))
        ink = [p for p, pr in zip(paths, printed) if not pr]
        strokes = []
        for kd, subs, w, *_ in ink:
            if kd == "f":
                cl = centre_line_pairs(subs)
                if cl:
                    strokes.append(cl)
            else:
                strokes.append(subs)
        cells = layout(sh)[pno]["cells"]
        where = assign(strokes, cells)
        n_strokes += len(strokes)
        n_out += sum(w is None for w in where)
        by_cell = {}
        for s, i in zip(strokes, where):
            if i is not None:
                by_cell.setdefault(i, []).extend(s)
        for i, c in enumerate(cells):
            S = by_cell.get(i)
            if not S:
                continue
            u = c["w"] if c["kind"] == "box" else c["h"]
            st = [[[round((x - c["x"]) / u, 4), round((y - c["y"]) / u, 4), 0] for x, y in smooth(np.asarray(p) * 10) / 10]
                  for p in S if len(p)]
            docs.setdefault(c["key"], _doc(c))["samples"].append({"strokes": st, "w": 0, "h": 0, "pointer": "pdf", "at": c["sample"]})
        found.append(pno + 1)
    for d in docs.values():
        d["samples"].sort(key=lambda s: s["at"])
    print(f"{pdf}: pages {found} of {sheet}; {n_strokes} strokes, {n_strokes - n_out} placed, {n_out} outside every area",
          flush=True)
    return sheet, docs, {"pages": found, "strokes": n_strokes, "outside": n_out}


# ------------------------------------------------------------------ photos and scans
def read_photo(paths):
    import cv2
    from p3.paper import PX, ink_mask, rectify, thin, trace
    docs, sheet, found = {}, None, []
    for f in paths:
        try:
            page = rectify(f)
        except RuntimeError as e:
            print(f"{f}: not a sheet page ({e}), skipped", flush=True)
            continue
        g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
        bits = []
        for b in range(N_CODE):
            cx, cy, r = (CODE_X + b * CODE_STEP) * PX, CODE_Y * PX, CODE_S * PX * 0.3
            bits.append(int(g[int(cy - r):int(cy + r), int(cx - r):int(cx + r)].mean() < 110))
        code = decode(bits)
        if code is None:
            print(f"{f}: no page code ({bits}), skipped", flush=True)
            continue
        sh, pno = code
        if sheet and sh != sheet:
            print(f"{f}: page of {sh}, not {sheet}; skipped", flush=True)
            continue
        sheet = sh
        ink = ink_mask(page)
        for c in layout(sh)[pno]["cells"]:
            ins = 0.7 if c["kind"] == "box" else 0.5
            x0, x1 = int((c["x"] + ins) * PX), int((c["x"] + c["w"] - ins) * PX)
            if c["kind"] == "line":
                # the printed line of text ends ~1 mm above the band: read from just above the band
                y0, y1, oy = int((c["y"] - 0.6) * PX), int((c["y"] + c["h"] + 2.0) * PX), 0.6 * PX
            else:
                y0, y1, oy = int((c["y"] + ins) * PX), int((c["y"] + c["h"] - ins) * PX), -ins * PX
            m = ink[y0:y1, x0:x1]
            if m.sum() < 25:
                continue
            S = trace(thin(m))
            if not S:
                continue
            u = (c["w"] if c["kind"] == "box" else c["h"]) * PX
            ox = -ins * PX
            st = [[[round((float(x) - ox) / u, 4), round((float(y) - oy) / u, 4), 0] for x, y in s] for s in S]
            docs.setdefault(c["key"], _doc(c))["samples"].append({"strokes": st, "w": int(c["w"] * PX), "h": int(c["h"] * PX),
                                                                  "pointer": "paper", "at": c["sample"]})
        found.append(pno + 1)
        print(f"{f}: {sh} page {pno + 1}", flush=True)
    for d in docs.values():
        d["samples"].sort(key=lambda s: s["at"])
    return sheet, docs, {"pages": found}


# ------------------------------------------------------------------ web sheet export
def read_web(path):
    """the web sheet's download ({"sheet", "docs": [...]}) or a folder of artifact-db documents"""
    if os.path.isdir(path):
        docs = {d["key"]: d for d in (json.load(open(f)) for f in glob.glob(os.path.join(path, "*.json"))) if d.get("key")}
        sheet = next((d.get("sheet") for d in docs.values() if d.get("sheet")), "short_zh")
    else:
        J = json.load(open(path))
        sheet, docs = J["sheet"], {d["key"]: d for d in J["docs"]}
    return sheet, docs, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("how", choices=["pdf", "photo", "web"])
    ap.add_argument("--pdf")
    ap.add_argument("--images", nargs="+")
    ap.add_argument("--json")
    ap.add_argument("--sheet", default=None, help="only needed for a PDF whose page codes were lost")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    if a.how == "pdf":
        sheet, docs, extra = read_pdf(a.pdf, a.sheet)
    elif a.how == "photo":
        sheet, docs, extra = read_photo(a.images)
    else:
        sheet, docs, extra = read_web(a.json)
    save(a.name, sheet, docs, a.how, extra)


if __name__ == "__main__":
    main()
