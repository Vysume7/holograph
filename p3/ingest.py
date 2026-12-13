"""P3: turn a glyph-sheet export into a user kit in the P2 format (p2.user), so the P2 page
composer and formula writer can write in that person's hand.

Input: the "p3" collection of the glyph sheet artifact, exported with ArtifactData `list` +
`out_dir` (one JSON per item, see p3.sheet), or a simulated export (p3.simulate).

  boxes      15 Chinese characters -> SDT style images (rendered like SDT's: 64 px, 1 px strokes)
             digits (x2), 15 letters, 12 symbols -> the user's own glyphs
  kit lines  aligned to their text with the recogniser-guided DP of B2 (bench.b2_text), then
             -> page-style vector (p2.user.page_style) and more own digits
  held lines aligned the same way, never used for generation: held-out real glyphs and style

  python -m p3.ingest --export data/p3/export/me --name me      # -> data/p3/users.pkl[name], check sheet
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F

from bench.b1_cross import render
from bench.b2_consistency import reliable
from bench.b2_text import EXP_W, _candidates, _dp, char_features, kind
from p2.user import page_style
from p3.sheet import TEXT_CHAR, items

OUT = "data/p3/users.pkl"
SCALE = 100.0      # sheet units (box side or pad height) -> pen units


def load_export(folder):
    docs = {}
    for p in sorted(glob.glob(os.path.join(folder, "**", "*.json"), recursive=True)):
        d = json.load(open(p))
        d = d.get("data", d) if "key" not in d else d
        if d.get("key"):
            docs[d["key"]] = d
    return docs


def arrays(sample):
    """[(N, 2) float arrays] in pen units, y down; zero-length strokes (taps) kept as one point."""
    out = []
    for st in sample.get("strokes", []):
        a = np.asarray([[p[0] * SCALE, p[1] * SCALE] for p in st], np.float64)
        if len(a):
            out.append(a)
    return out


def align_line(S, text, model, cls, w_geo=0.3, max_merge=8, dev=None):
    """Recogniser-guided segmentation of one line (as bench.b2_text.align). -> rows like
    data/casia_*/chars_aligned.pkl, or [] if the line cannot be split into len(text) characters."""
    if dev is None:
        from p2.generate import best_device
        dev = best_device()
    page = {"writer": "u", "page": 0, "split": "sheet", "strokes": S,
            "lines": [{"strokes": list(range(len(S))), "text": text}]}
    _, _, res = _candidates((page, max_merge))
    if not res:
        return []
    r = res[0]
    with torch.no_grad():
        lp = torch.cat([F.log_softmax(model(torch.from_numpy(r["imgs"][a:a + 4096]).to(dev)).float(), 1)
                        for a in range(0, len(r["imgs"]), 4096)]).cpu().numpy()
    top = lp.argmax(1)
    lab = [cls.get(ch, -1) for ch in text]
    kinds = [kind(ch) for ch in text]
    geo = r["geo"]

    def cost_of(k, s):
        v = -lp[s, lab[k]] if lab[k] >= 0 else 3.0
        mu, sd = EXP_W[kinds[k] if kinds[k] in EXP_W else "cjk"]
        return v + w_geo * (((geo[s, 0] - mu) / (2 * sd)) ** 2 + 20 * geo[s, 2])
    path = _dp(text, len(r["prims"]), r["spans"], cost_of)
    if path is None:
        return []
    rows = []
    for k, s in enumerate(path):
        i, j = r["spans"][s]
        a, b = r["prims"][i][0], r["prims"][j - 1][1]
        f = char_features(S[a:b])
        f.update(pos=k, ch=text[k], kind=kinds[k], H=r["H"], n_chars=len(text), strokes=(a, b),
                 logp=float(lp[s, lab[k]]) if lab[k] >= 0 else np.nan,
                 top1=bool(lab[k] >= 0 and top[s] == lab[k]))
        rows.append(f)
    return rows


def build(docs, recog="runs/b2/recog.pt", dev=None, its=None):
    """its: the sheet's items (p3.sheet.items() format); P11 sheets (p11.sheets.items) add the parts
    up (capital letters, like en), gk (Greek, like op) and fm (formula lines, kept as they are)."""
    from bench.b2_pot import load_recog
    if dev is None:
        from p2.generate import best_device
        dev = best_device()
    model, cls = load_recog(recog, dev)
    kit_zh, kit_digits, kit_letters, kit_ops, lines = [], [], [], [], {"ln": [], "ho": [], "fm": []}
    missing = []
    for key, part, need, kd, text, latex in (its if its is not None else items()):
        d = docs.get(key)
        if d and d.get("text"):
            text = d["text"]            # the document's own text wins (simulated sheets write other characters)
        samples = [arrays(s) for s in (d or {}).get("samples", [])]
        samples = [s for s in samples if s]
        if len(samples) < need:
            missing.append(f"{key} {text} ({len(samples)}/{need})")
        if kd == "box":
            for s in samples:
                if part == "zh":
                    kit_zh.append((text, s))
                elif part == "dg":
                    kit_digits.append((text, s))
                elif part in ("en", "up"):
                    kit_letters.append((text, s))
                else:
                    kit_ops.append((TEXT_CHAR.get(text, text), latex, s))
        else:
            if samples:
                lines[part].append((text, samples[-1]))      # the latest attempt
    rows = {"ln": [], "ho": []}
    for part in ("ln", "ho"):
        for li, (text, S) in enumerate(lines[part]):
            rs = align_line(S, text, model, cls, dev=dev)
            for r in rs:
                r.update(page=0 if part == "ln" else 1, line=li, writer="sheet", split=part,
                         stroke_list=S[r["strokes"][0]:r["strokes"][1]])
            rows[part] += rs
    zh_imgs = [render(s, width=1) for _, s in kit_zh]
    if not zh_imgs:              # no boxed Chinese: use the reliable Chinese of the kit lines
        zh_imgs = [render(r["stroke_list"], width=1) for r in rows["ln"] if r["kind"] == "cjk" and reliable(r)]
    zh_style = np.stack([zh_imgs[i % len(zh_imgs)] for i in range(15)]).astype(np.uint8) if zh_imgs else None
    line_digits = [(r["ch"], r["stroke_list"]) for r in rows["ln"] if r["kind"] == "digit" and reliable(r)]
    held = rows["ho"]
    user = {
        "zh_style": zh_style,
        "kit_zh": kit_zh,
        "kit_digits": kit_digits + line_digits,
        "kit_box_digits": kit_digits,
        "kit_line_digits": line_digits,
        "kit_letters": kit_letters,
        "kit_ops": [(c, s) for c, _, s in kit_ops],
        "kit_ops_latex": [(l, s) for _, l, s in kit_ops],
        "style": page_style(rows["ln"]),
        "kit_rows": rows["ln"],
        "held_rows": held,
        "held_zh": [r["stroke_list"] for r in held if r["kind"] == "cjk" and reliable(r)],
        "held_digits": [(r["ch"], r["stroke_list"]) for r in held if r["kind"] == "digit" and reliable(r)],
        "held_latin": [(r["ch"], r["stroke_list"]) for r in held if r["kind"] == "latin" and reliable(r)],
        "held_style": page_style(held, shrink=False),
        "lines": lines,
        "missing": missing,
    }
    return user


def check_sheet(user, out_png):
    """One image: the boxed glyphs, then every line with its character boxes (green = reliable)."""
    from PIL import Image, ImageDraw

    def strokes_img(strokes, px, by_height=False):
        P = np.concatenate(strokes)
        lo, hi = P.min(0), P.max(0)
        k = px / max((hi - lo)[1] if by_height else (hi - lo).max(), 1e-6)
        w, h = int((hi - lo)[0] * k) + 12, int((hi - lo)[1] * k) + 12
        im = Image.new("RGB", (max(w, 8), max(h, 8)), "white")
        d = ImageDraw.Draw(im)
        for s in strokes:
            q = [tuple(v) for v in (s - lo) * k + 6]
            d.line(q if len(q) > 1 else q * 2, fill=(20, 24, 40), width=2)
        return im, lo, k
    tiles = [g for _, g in user["kit_zh"]] + [g for _, g in user["kit_box_digits"]] + \
        [g for _, g in user["kit_letters"]] + [g for _, g in user["kit_ops"]]
    rows_img = []
    cur, cw = [], 0
    for g in tiles:
        im, _, _ = strokes_img(g, 56)
        im.thumbnail((70, 70))
        cur.append(im)
        cw += 74
        if cw > 1300:
            rows_img.append(cur)
            cur, cw = [], 0
    if cur:
        rows_img.append(cur)
    line_imgs = []
    for part in ("ln", "ho"):
        rs_all = user["kit_rows"] if part == "ln" else user["held_rows"]
        for li, (text, S) in enumerate(user["lines"][part]):
            im, lo, k = strokes_img(S, 90, by_height=True)
            if im.width > 1340:
                k2 = 1340 / im.width
                im = im.resize((1340, int(im.height * k2)))
                k *= k2
            else:
                k2 = 1.0
            d = ImageDraw.Draw(im)
            for r in rs_all:
                if r["line"] != li:
                    continue
                col = (30, 140, 80) if reliable(r) else (200, 80, 20)
                box = [(r["x0"] - lo[0]) * k + 6 * k2, (r["y0"] - lo[1]) * k + 6 * k2,
                       (r["x1"] - lo[0]) * k + 6 * k2, (r["y1"] - lo[1]) * k + 6 * k2]
                d.rectangle(box, outline=col, width=1)
            line_imgs.append(im)
    H = sum(74 for _ in rows_img) + sum(im.height + 16 for im in line_imgs) + 20
    sheet = Image.new("RGB", (1360, H), "white")
    y = 10
    for r in rows_img:
        x = 10
        for im in r:
            sheet.paste(im, (x, y))
            x += 74
        y += 74
    for im in line_imgs:
        sheet.paste(im, (10, y))
        y += im.height + 16
    sheet.save(out_png)


def summary(user):
    st = user["style"]
    n_rel = sum(reliable(r) for r in user["kit_rows"])
    return (f"Chinese boxes {len(user['kit_zh'])}, digits {len(user['kit_box_digits'])} boxed + "
            f"{len(user['kit_line_digits'])} from lines, letters {len(user['kit_letters'])}, symbols {len(user['kit_ops'])}; "
            f"kit lines {len(user['lines']['ln'])} ({n_rel}/{len(user['kit_rows'])} characters reliable), "
            f"held lines {len(user['lines']['ho'])} (Chinese {len(user['held_zh'])}, digits {len(user['held_digits'])}, "
            f"letters {len(user['held_latin'])}); style: rel_h_digit {st['rel_h_digit']:.2f} (n {st['n_rel_h_digit']}), "
            f"gap_cjk {st['gap_cjk']:.2f}, slant_cjk {st['slant_cjk']:.1f}, slant_digit {st['slant_digit']:.1f}; "
            f"missing: {', '.join(user['missing']) if user['missing'] else 'none'}")


def with_zh_k(user, k):
    """The same kit with only the first k boxed Chinese characters (sheet-size ablation)."""
    u = dict(user)
    u["kit_zh"] = user["kit_zh"][:k]
    imgs = [render(s, width=1) for _, s in u["kit_zh"]]
    u["zh_style"] = np.stack([imgs[i % len(imgs)] for i in range(15)]).astype(np.uint8)
    return u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", help="one export folder")
    ap.add_argument("--name")
    ap.add_argument("--batch", help="a folder of export folders (p3.simulate); names = folder names")
    ap.add_argument("--zh-k", type=int, nargs="*", default=[], help="batch: also store <name>@zh<k> kits")
    ap.add_argument("--recog", default="runs/b2/recog.pt")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    users = pickle.load(open(args.out, "rb")) if os.path.exists(args.out) else {}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs("runs/p3", exist_ok=True)
    if args.batch:
        for name in sorted(os.listdir(args.batch)):
            user = build(load_export(os.path.join(args.batch, name)), args.recog)
            users[name] = user
            for k in args.zh_k:
                users[f"{name}@zh{k}"] = with_zh_k(user, k)
            print(name, summary(user), flush=True)
        pickle.dump(users, open(args.out, "wb"))
        print("->", args.out)
        return
    user = build(load_export(args.export), args.recog)
    users[args.name] = user
    pickle.dump(users, open(args.out, "wb"))
    check_sheet(user, f"runs/p3/check_{args.name}.png")
    print(args.name, summary(user))
    print(f"-> {args.out}, runs/p3/check_{args.name}.png")


if __name__ == "__main__":
    main()
