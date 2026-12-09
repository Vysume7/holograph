"""P9: the paper template library.

Every template is a spec (the keys p1.page / p2.page.set_paper / p3.write read for writing:
color, spacing_mm, first_mm, columns_mm, grid, margin_mm, ...) plus what is printed on it, given
as drawing elements in mm so the raster looks (p3.look, p9.photo) and the vector PDF (p9.pdf)
print exactly the same template.

  python -m p9.papers --out runs/p9/papers      # one PNG per template and a contact sheet

Extra spec keys (P9):
  last_mm      rulings stop here (Cornell: the summary box below)
  bottom_mm    writing stops here
  dots         a dot grid instead of lines (with grid=True: rows at the person's own pitch)
  minor_mm / major_mm   graph paper: fine lines and bold lines every so many mm
  ink          default ink colour for this paper (dark paper: light ink)
  decor        extra printed elements, a list of dicts in mm:
                 {"t": "line", "p": (x0, y0, x1, y1), "c": rgb, "w": mm}
                 {"t": "rect", "p": (x0, y0, x1, y1), "c": rgb, "w": mm, "fill": rgb | None}
                 {"t": "text", "p": (x, y), "s": "姓名", "size": mm (cap height), "c": rgb}
                 {"t": "circle", "p": (x, y), "r": mm, "c": rgb, "fill": rgb | None, "w": mm}
  fields       where printed form fields are (mm, baseline): --header's words go there in order
               (name, student number, ...) instead of the top right
  screen_only  only on a screen (dark templates of notes apps): no photo or scan of it
  stock        what the sheet physically is, for photos (p9.photo): print / spiral / exercise /
               scratch / legal / notebook
"""
import argparse
import os

import numpy as np

A4_W, A4_H = 210.0, 297.0
GREY = (208, 210, 211)
BLUE = (150, 182, 222)
LBLUE = (178, 202, 230)
RED = (226, 120, 120)
GREEN = (176, 206, 196)


def ruled(sp, first, color=(252, 252, 249), rule=GREY, w=0.25, cols=((8.0, 202.0),), **kw):
    d = {"color": color, "rule_color": rule, "rule_w_mm": w, "spacing_mm": sp, "first_mm": first,
         "columns_mm": [tuple(c) for c in cols]}
    d.update(kw)
    return d


def _header_fields(labels, y, x0=14.0, x1=196.0, size=3.0, c=(110, 110, 112)):
    """printed labels with an underline after each: 姓名 ______ 学号 ______"""
    out, n = [], len(labels)
    step = (x1 - x0) / n
    for k, lab in enumerate(labels):
        x = x0 + k * step
        tw = size * 1.05 * len(lab) + 1.5
        out.append({"t": "text", "p": (x, y), "s": lab, "size": size, "c": c})
        out.append({"t": "line", "p": (x + tw, y + 0.6, x + step - 4.0, y + 0.6), "c": c, "w": 0.2})
    return out


def _table(x0, y0, x1, y1, rows, cols_frac, labels, c=(90, 92, 96), size=2.8):
    """a printed table: outer box, row lines, column lines; labels in given cells"""
    out = [{"t": "rect", "p": (x0, y0, x1, y1), "c": c, "w": 0.35, "fill": None}]
    rh = (y1 - y0) / rows
    for r in range(1, rows):
        out.append({"t": "line", "p": (x0, y0 + r * rh, x1, y0 + r * rh), "c": c, "w": 0.2})
    xs = [x0 + f * (x1 - x0) for f in cols_frac]
    for x in xs:
        out.append({"t": "line", "p": (x, y0, x, y1), "c": c, "w": 0.2})
    edges = [x0] + xs + [x1]
    for (r, k), lab in labels.items():
        out.append({"t": "text", "p": (edges[k] + 1.5, y0 + r * rh + 0.5 * rh + 0.5 * size), "s": lab, "size": size, "c": c})
    return out


def _papers():
    P = {}
    # ---- plain and ruled
    P["blank_white"] = {"color": (252, 252, 250), "rule_color": (0, 0, 0), "rule_w": 0, "invisible": True,
                        "spacing_mm": 8.0, "first_mm": 16.0, "columns_mm": [(12.0, 200.0)], "stock": "print"}
    P["ruled_wide"] = ruled(8.7, 22.0, stock="notebook")                 # college wide ruled
    P["ruled_medium"] = ruled(7.1, 20.0, stock="notebook")               # college ruled
    P["ruled_narrow"] = ruled(6.0, 18.0, stock="notebook")
    P["ruled_margin"] = ruled(7.1, 24.0, rule=LBLUE, margin_mm=30.0, margin_color=RED, cols=((0.0, 210.0),),
                              stock="spiral",
                              decor=[{"t": "line", "p": (0, 16.0, 210, 16.0), "c": LBLUE, "w": 0.35}])
    P["ruled_gray_ipad"] = ruled(7.5, 20.0, color=(250, 250, 250), rule=(214, 214, 216), cols=((10.0, 200.0),),
                                 stock="print")
    P["ruled_kraft"] = ruled(7.5, 20.0, color=(222, 204, 172), rule=(176, 150, 112), cols=((10.0, 200.0),),
                             stock="notebook")
    P["ruled_pastel_blue"] = ruled(7.5, 20.0, color=(232, 240, 250), rule=(170, 192, 222), cols=((10.0, 200.0),),
                                   stock="notebook")
    P["ruled_pastel_green"] = ruled(7.5, 20.0, color=(232, 246, 234), rule=(160, 200, 170), cols=((10.0, 200.0),),
                                    stock="notebook")
    # ---- squared, dots, graph
    P["grid4"] = {"color": (251, 251, 248), "rule_color": GREEN, "rule_w_mm": 0.17, "spacing_mm": 4.0,
                  "first_mm": 12.0, "columns_mm": [(10.0, 202.0)], "grid": True, "line_every": 2, "stock": "notebook"}
    P["grid5_blue"] = {"color": (251, 251, 249), "rule_color": (180, 198, 226), "rule_w_mm": 0.17, "spacing_mm": 5.0,
                       "first_mm": 12.0, "columns_mm": [(10.0, 200.0)], "grid": True, "line_every": 2,
                       "stock": "spiral"}
    P["dots5"] = {"color": (251, 251, 249), "rule_color": (150, 150, 154), "rule_w_mm": 0.0, "spacing_mm": 5.0,
                  "first_mm": 12.0, "columns_mm": [(10.0, 200.0)], "grid": True, "dots": True, "line_every": 2,
                  "stock": "print"}
    P["graph_mm"] = {"color": (252, 252, 247), "rule_color": (236, 168, 120), "rule_w_mm": 0.1, "spacing_mm": 10.0,
                     "first_mm": 15.0, "columns_mm": [(15.0, 195.0)], "grid": True, "minor_mm": 1.0,
                     "mid_mm": 5.0, "line_every": 1, "last_mm": 285.0, "stock": "print"}
    P["engineering"] = {"color": (226, 240, 214), "rule_color": (150, 196, 150), "rule_w_mm": 0.13,
                        "spacing_mm": 5.0, "first_mm": 25.0, "columns_mm": [(12.0, 198.0)], "grid": True,
                        "line_every": 2, "stock": "print",
                        "decor": [{"t": "line", "p": (12.0, 21.0, 198.0, 21.0), "c": (90, 150, 100), "w": 0.45},
                                  {"t": "line", "p": (60.0, 10.0, 60.0, 21.0), "c": (90, 150, 100), "w": 0.3},
                                  {"t": "line", "p": (150.0, 10.0, 150.0, 21.0), "c": (90, 150, 100), "w": 0.3}]}
    # ---- note systems
    P["cornell"] = ruled(7.1, 30.0, color=(252, 252, 250), rule=(200, 204, 210), cols=((62.0, 202.0),),
                         last_mm=236.0, bottom_mm=238.0, stock="print",
                         decor=[{"t": "line", "p": (8.0, 24.0, 202.0, 24.0), "c": (120, 130, 150), "w": 0.4},
                                {"t": "line", "p": (58.0, 24.0, 58.0, 240.0), "c": (120, 130, 150), "w": 0.4},
                                {"t": "line", "p": (8.0, 240.0, 202.0, 240.0), "c": (120, 130, 150), "w": 0.4},
                                {"t": "text", "p": (10.0, 21.0), "s": "Topic", "size": 2.4, "c": (130, 136, 150)},
                                {"t": "text", "p": (10.0, 245.0), "s": "Summary", "size": 2.4, "c": (130, 136, 150)}])
    P["legal_yellow"] = ruled(7.1, 32.0, color=(252, 244, 170), rule=(150, 176, 206), cols=((0.0, 210.0),),
                              margin_mm=32.0, margin_color=(220, 110, 110), stock="legal",
                              decor=[{"t": "line", "p": (34.0, 0, 34.0, A4_H), "c": (220, 110, 110), "w": 0.25}])
    P["two_column"] = ruled(7.1, 20.0, color=(252, 252, 250), rule=GREY, cols=((10.0, 102.0), (108.0, 200.0)),
                            stock="print",
                            decor=[{"t": "line", "p": (105.0, 16.0, 105.0, 288.0), "c": (200, 200, 202), "w": 0.25}])
    # ---- school sheets
    hdr = _header_fields(["姓名", "学号", "课程", "日期"], 14.0)
    P["answer_sheet"] = ruled(8.0, 32.0, color=(253, 253, 251), rule=(206, 206, 206), cols=((14.0, 196.0),),
                              stock="print",
                              fields=[(14.0 + k * 45.5 + 10.0, 13.6) for k in range(4)],
                              decor=hdr + [{"t": "rect", "p": (10.0, 20.0, 200.0, 287.0), "c": (130, 130, 134), "w": 0.35,
                                            "fill": None},
                                           {"t": "text", "p": (90.0, 8.5), "s": "作 业 纸", "size": 3.6, "c": (90, 90, 94)}])
    lab = _table(12.0, 12.0, 198.0, 36.0, 3, [0.16, 0.5, 0.66],
                 {(0, 0): "实验名称", (1, 0): "姓名", (1, 2): "学号", (2, 0): "日期", (2, 2): "成绩"})
    P["lab_report"] = ruled(7.5, 46.0, color=(253, 253, 251), rule=(208, 208, 210), cols=((12.0, 198.0),),
                            stock="print",
                            fields=[(44.0, 26.5), (137.0, 26.5), (44.0, 18.5), (137.0, 34.5)],
                            decor=lab + [{"t": "text", "p": (86.0, 8.0), "s": "实 验 报 告", "size": 3.6, "c": (70, 70, 74)},
                                         {"t": "line", "p": (12.0, 40.0, 198.0, 40.0), "c": (90, 92, 96), "w": 0.35}])
    P["exercise_book"] = ruled(9.0, 28.0, color=(246, 244, 236), rule=(150, 182, 222), cols=((0.0, 210.0),),
                              margin_mm=22.0, margin_color=RED, stock="exercise",
                              decor=_header_fields(["第    次作业", "批改"], 12.0, x0=26.0, x1=190.0))
    P["university_hw"] = ruled(8.0, 31.0, color=(253, 253, 251), rule=(204, 206, 208), w=0.24,
                              cols=((12.0, 198.0),), margin_mm=22.0, margin_color=RED, stock="print",
                              fields=[(25.0 + k * 34.6 + 7.5, 16.6) for k in range(5)],
                              decor=_header_fields(["课程", "姓名", "学号", "班级", "日期"], 17.0, x0=25.0, x1=198.0, size=2.6)
                              + [{"t": "text", "p": (98.0, 9.5), "s": "作 业 纸", "size": 3.4, "c": (80, 82, 86)},
                                 {"t": "line", "p": (12.0, 22.0, 198.0, 22.0), "c": (130, 134, 140), "w": 0.45},
                                 {"t": "line", "p": (12.0, 23.2, 198.0, 23.2), "c": (130, 134, 140), "w": 0.22}])
    uni_lab = _table(12.5, 12.0, 197.5, 36.0, 3, [0.15, 0.52, 0.65],
                     {(0, 0): "实验名称", (0, 2): "专业", (1, 0): "姓名", (1, 2): "学号",
                      (2, 0): "日期", (2, 2): "成绩"})
    P["uni_lab_grid"] = {"color": (252, 252, 250), "rule_color": (180, 200, 228), "rule_w_mm": 0.17,
                         "spacing_mm": 5.0, "first_mm": 44.0, "last_mm": 285.0,
                         "columns_mm": [(12.5, 197.5)], "grid": True, "line_every": 2, "stock": "print",
                         "fields": [(42.0, 18.0), (135.0, 18.0), (42.0, 26.0), (135.0, 26.0),
                                    (42.0, 34.0), (135.0, 34.0)],
                         "decor": uni_lab + [{"t": "text", "p": (86.0, 8.5), "s": "实 验 报 告", "size": 3.5,
                                              "c": (72, 74, 78)}]}
    seal = [{"t": "line", "p": (22.0, y, 22.0, min(y + 3.2, 287.0)), "c": (110, 112, 116), "w": 0.35}
            for y in np.arange(10.0, 287.0, 5.6)]
    seal += [{"t": "text", "p": (9.5, y), "s": ch, "size": 3.6, "c": (96, 98, 102)}
             for ch, y in (("密", 85.0), ("封", 148.0), ("线", 211.0))]
    P["exam_paper"] = ruled(8.5, 34.0, color=(253, 253, 251), rule=(202, 204, 208), w=0.24,
                           cols=((28.0, 198.0),), stock="print",
                           fields=[(28.0 + k * 42.5 + 8.0, 17.6) for k in range(4)],
                           decor=_header_fields(["学院", "专业", "姓名", "学号"], 18.0, x0=28.0, x1=198.0, size=2.8)
                           + seal
                           + [{"t": "text", "p": (96.0, 10.5), "s": "答 题 纸", "size": 3.6, "c": (75, 77, 82)},
                              {"t": "line", "p": (28.0, 24.5, 198.0, 24.5), "c": (120, 122, 126), "w": 0.35}])
    punches = []
    for k in range(26):
        py = 23.5 + k * 10.0
        punches.append({"t": "circle", "p": (9.5, py), "r": 2.3, "c": (236, 232, 220), "fill": (236, 232, 220), "w": 0})
        punches.append({"t": "circle", "p": (9.5, py), "r": 2.3, "c": (196, 188, 174), "fill": None, "w": 0.22})
    P["looseleaf_b5"] = ruled(7.5, 20.0, color=(252, 248, 232), rule=(212, 204, 188), w=0.22,
                             cols=((17.0, 200.0),), stock="print", decor=punches)
    P["scratch"] = {"color": (236, 230, 212), "rule_color": (0, 0, 0), "rule_w": 0, "invisible": True,
                    "spacing_mm": 8.0, "first_mm": 14.0, "columns_mm": [(10.0, 202.0)], "stock": "scratch"}
    # ---- dark
    P["dark_ruled"] = ruled(7.5, 20.0, color=(38, 42, 50), rule=(74, 80, 94), cols=((10.0, 200.0),),
                            ink=(236, 236, 228), stock="print", screen_only=True)
    P["dark_dots"] = {"color": (24, 24, 27), "rule_color": (84, 84, 90), "rule_w_mm": 0.0, "spacing_mm": 5.0,
                      "first_mm": 12.0, "columns_mm": [(10.0, 200.0)], "grid": True, "dots": True, "line_every": 2,
                      "ink": (240, 240, 236), "stock": "print", "screen_only": True}
    return P


PAPERS9 = _papers()


# ------------------------------------------------------------------ elements

def rules_mm(spec):
    """ruling y positions in mm (what p1.page.paper_rules gives in px)"""
    ys, y = [], spec["first_mm"]
    last = spec.get("last_mm", A4_H - 8.0)
    while y < last:
        ys.append(y)
        y += spec["spacing_mm"]
    return ys


def elements(spec):
    """everything printed on the sheet, in mm"""
    if not spec or spec.get("invisible"):
        return list(spec.get("decor", [])) if spec else []
    out = []
    col = tuple(int(c) for c in spec["rule_color"])
    w = spec.get("rule_w_mm", spec.get("rule_w", 3) * 25.4 / 300)
    ys = rules_mm(spec)
    cols = spec["columns_mm"]
    if spec.get("minor_mm"):                                   # graph paper: 1 / 5 / 10 mm
        x0, x1 = cols[0]
        y0, y1 = ys[0], ys[-1]
        mi, md, mj = spec["minor_mm"], spec["mid_mm"], spec["spacing_mm"]
        n = int(round((x1 - x0) / mi))
        for k in range(n + 1):
            x = x0 + k * mi
            ww = w * (3.0 if abs((k * mi) % mj) < 1e-6 else 1.8 if abs((k * mi) % md) < 1e-6 else 1.0)
            out.append({"t": "line", "p": (x, y0, x, y1), "c": col, "w": ww})
        n = int(round((y1 - y0) / mi))
        for k in range(n + 1):
            y = y0 + k * mi
            ww = w * (3.0 if abs((k * mi) % mj) < 1e-6 else 1.8 if abs((k * mi) % md) < 1e-6 else 1.0)
            out.append({"t": "line", "p": (x0, y, x1, y), "c": col, "w": ww})
    elif spec.get("dots"):
        x0, x1 = cols[0]
        xs = np.arange(x0, x1 + 1e-6, spec["spacing_mm"])
        for y in ys:
            for x in xs:
                out.append({"t": "circle", "p": (float(x), y), "r": 0.28, "c": col, "fill": col, "w": 0})
    else:
        for y in ys:
            for a, b in cols:
                out.append({"t": "line", "p": (a, y, b, y), "c": col, "w": w})
        if spec.get("grid"):
            x = cols[0][0]
            while x <= cols[0][1] + 1e-6:
                out.append({"t": "line", "p": (x, ys[0], x, ys[-1]), "c": col, "w": w})
                x += spec["spacing_mm"]
    if spec.get("margin_mm"):
        out.append({"t": "line", "p": (spec["margin_mm"], 0, spec["margin_mm"], A4_H),
                    "c": tuple(spec["margin_color"]), "w": 0.3})
    out += spec.get("decor", [])
    return out


_FONT = None


def _fandol():
    """FandolHei from the TeX installation (always there with ctex)"""
    import subprocess
    from p1.paths import texbin
    d = texbin()
    if not d:
        return ""
    try:
        r = subprocess.run([os.path.join(d, "kpsewhich"), "FandolHei-Regular.otf"], capture_output=True, text=True, timeout=20)
        return r.stdout.strip()
    except Exception:
        return ""


def font_path():
    """a CJK font for printed labels (answer sheet, lab report)"""
    global _FONT
    if _FONT is None:
        cands = ["/System/Library/Fonts/STHeiti Light.ttc", "/System/Library/Fonts/PingFang.ttc",
                 "/System/Library/Fonts/Hiragino Sans GB.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
        _FONT = next((c for c in cands if os.path.exists(c)), "") or _fandol()
    return _FONT


def raster(img, spec, dpi=300, light=None):
    """print the template's elements onto an RGB uint8 image (page px at dpi)"""
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    els = elements(spec)
    if not els:
        return img
    mm = dpi / 25.4
    a = np.ascontiguousarray(img.copy())
    SH = 4
    texts = []
    for e in els:
        c = tuple(int(v) for v in e["c"])
        if e["t"] == "line":
            x0, y0, x1, y1 = (v * mm for v in e["p"])
            th = max(1, int(round(e["w"] * mm)))
            cv2.line(a, (int(x0 * 16), int(y0 * 16)), (int(x1 * 16), int(y1 * 16)), c, th, cv2.LINE_AA, SH)
        elif e["t"] == "rect":
            x0, y0, x1, y1 = (v * mm for v in e["p"])
            if e.get("fill") is not None:
                cv2.rectangle(a, (int(x0), int(y0)), (int(x1), int(y1)), tuple(int(v) for v in e["fill"]), -1)
            th = max(1, int(round(e["w"] * mm)))
            cv2.rectangle(a, (int(x0 * 16), int(y0 * 16)), (int(x1 * 16), int(y1 * 16)), c, th, cv2.LINE_AA, SH)
        elif e["t"] == "circle":
            x, y = (v * mm for v in e["p"])
            r = e["r"] * mm
            if e.get("fill") is not None:
                cv2.circle(a, (int(x * 16), int(y * 16)), int(r * 16), c, -1, cv2.LINE_AA, SH)
            else:
                cv2.circle(a, (int(x * 16), int(y * 16)), int(r * 16), c, max(1, int(e.get("w", 0.2) * mm)),
                           cv2.LINE_AA, SH)
        elif e["t"] == "text":
            texts.append(e)
    if texts and font_path():
        im = Image.fromarray(a)
        d = ImageDraw.Draw(im)
        for e in texts:
            size = int(e["size"] * mm / 0.72)
            f = ImageFont.truetype(font_path(), size)
            x, y = (v * mm for v in e["p"])
            d.text((x, y), e["s"], font=f, fill=tuple(int(v) for v in e["c"]), anchor="ls")
        a = np.asarray(im)
    if light is not None:                                       # printed: it takes the paper's light too
        a = np.clip(a.astype(np.float32) * (0.985 + 0.015 * light[..., None]), 0, 255).astype(np.uint8)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/p9/papers")
    a = ap.parse_args()
    from PIL import Image
    import p1.page as P
    os.makedirs(a.out, exist_ok=True)
    thumbs = []
    for name, spec in P.PAPERS.items():
        base = np.broadcast_to(np.array(spec.get("color", P.PAPER), np.uint8), (P.H, P.W, 3)).copy()
        im = Image.fromarray(raster(base, spec))
        im.save(os.path.join(a.out, f"{name}.png"))
        t = im.resize((im.width // 6, im.height // 6), Image.LANCZOS)
        thumbs.append((name, t))
    from PIL import ImageDraw
    cols = 6
    tw, th = thumbs[0][1].size
    sheet = Image.new("RGB", (cols * (tw + 16) + 16, ((len(thumbs) + cols - 1) // cols) * (th + 40) + 16), (200, 200, 200))
    d = ImageDraw.Draw(sheet)
    for k, (name, t) in enumerate(thumbs):
        x, y = 16 + (k % cols) * (tw + 16), 16 + (k // cols) * (th + 40)
        sheet.paste(t, (x, y))
        d.text((x, y + th + 4), name, fill=(0, 0, 0))
    sheet.save(os.path.join(a.out, "_sheet.png"))
    print(len(thumbs), "templates ->", a.out)


if __name__ == "__main__":
    main()
