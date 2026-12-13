"""P5: from a person's iPad handwriting PDFs to a profile the page writer uses, fully automatic
(no glyph sheet, no hand-set parameters). GPU machine.

  python -m p3.auto prepare --pdfs <folder of PDFs> --name <name>

Stages (each cached in data/p3/<name>/; --redo <stage> ... recomputes from that stage on):

  extract   every page: ink paths -> centre-line strokes in mm, ruling lines   (p3.homework.extract)
  harvest   rows -> recogniser-guided segmentation -> confident characters (p >= 0.6), then the
            independent recogniser must agree (top-1, p >= 0.5; simple shapes stricter)
  style     page-style vector, ruled-paper habits, every segmented row           (p3.homework.style)
  kit       the person's sample kit in the P2/P3 user format, chosen automatically:
              SDT style references = 15 distinct confident Chinese characters of 4-14 strokes
              own digits / letters / operators = the most confident samples of each class
            files are split: every 8th PDF is held out (fine-tune model selection, evaluation)
  finetune  SDT Chinese decoder on the person's Chinese characters (held-out pages = test)
  pools     own Chinese used directly (very confident samples), recogniser-guarded warp pools of
            own digits/letters/operators, SDT English (styled by own letters and digits) for the
            letters never written
  measure   irregularity targets of the person's real pages: row statistics (p3.irregular),
            fractions (p3.fractions), scripts/roots/matrices (p3.formula_loose)

The page writer (p3.write) generates the Chinese characters a document needs on demand with the
fine-tuned model and caches them in gen.pkl.
"""
import argparse
import json
import os
import pickle
import re
from argparse import Namespace
from collections import defaultdict

import numpy as np

STAGES = ["extract", "harvest", "style", "kit", "finetune", "pools", "measure"]
SIMPLE = set("一二三十卜口丨人八入上下大小工土士干千个了力几又儿乙厂匕丁七九")
AMBIG = set("0oO1lI|") | set("cCkKpPsSuUvVwWxXzZ")
# operators worth taking from the person's pages: recogniser class -> (page char, latex label)
OPS = {"+": ("+", "+"), "-": ("-", "-"), "×": ("×", "\\times"), "÷": ("÷", "\\div"), "=": ("=", "="),
       "(": ("(", "("), ")": (")", ")"), "/": ("/", "/"), "%": ("%", "\\%"), ":": (":", ":"),
       "∑": ("Σ", "\\sum"), "∫": ("∫", "\\int"), "√": ("√", "\\sqrt"), "<": ("<", "<"), ">": (">", ">"),
       "≤": ("≤", "\\leq"), "≥": ("≥", "\\geq"), "≠": ("≠", "\\neq"), "≈": ("≈", "\\approx"), "∞": ("∞", "\\infty"),
       "[": ("[", "["), "]": ("]", "]"), "{": ("{", "\\{"), "}": ("}", "\\}"), "→": ("→", "\\rightarrow"),
       "±": ("±", "\\pm"), "∈": ("∈", "\\in"), "·": ("·", "\\cdot")}
OPS_NEED_P = 0.8            # operators are short strokes, easily confused: both recognisers this sure


def is_cjk(c):
    return "一" <= c <= "鿿"


def kind_of(c):
    if is_cjk(c):
        return "cjk"
    if c.isascii() and c.isdigit():
        return "digit"
    if c.isascii() and c.isalpha():
        return "latin"
    return "punct"


class Paths:
    def __init__(self, name):
        self.d = f"data/p3/{name}"
        os.makedirs(self.d, exist_ok=True)
        self.runs = f"runs/p5/{name}"
        os.makedirs(self.runs, exist_ok=True)

    def __getattr__(self, k):
        return os.path.join(self.__dict__["d"], {"pages": "pages.pkl", "chars_raw": "chars_p06.pkl",
                                                 "chars": "chars.pkl", "style": "style.pkl", "kit": "kit.pkl",
                                                 "sdt": "sdt_ft.pt", "gen": "gen.pkl", "targets": "targets.json"}[k])


def held_file(fname, files):
    return sorted(files).index(fname) % 8 == 3


# ------------------------------------------------------------------ stages

def st_extract(P, a):
    from p3.homework import extract
    extract(Namespace(pdfs=a.pdfs, procs=a.procs, out_pages=P.pages))


def st_harvest(P, a):
    import torch
    import torch.nn.functional as F
    from bench.b1_cross import render
    from bench.b2_pot import load_recog
    from p2.generate import best_device
    from p3.homework import harvest
    if not os.path.exists(P.chars_raw) or "extract" in a.redo:
        harvest(Namespace(pages=P.pages, out_chars=P.chars_raw, recog=a.recog, max_merge=8, w_geo=0.3, char_cost=1.0,
                          keep_p=0.6, freq="data/p3/casia_char_freq.json"))
    raw = pickle.load(open(P.chars_raw, "rb"))
    dev = best_device()
    rec, cls = load_recog(a.recog_eval, dev=dev)
    out, n_in = {}, 0
    for c, v in raw.items():
        n_in += len(v)
        if c not in cls:
            continue
        x = torch.tensor(np.stack([render(g["strokes"]) for g in v]), device=dev)
        with torch.no_grad():
            pr = torch.cat([F.softmax(rec(x[i:i + 2048]).float(), 1) for i in range(0, len(x), 2048)])
        top = pr.argmax(1).cpu().numpy()
        p2 = pr[:, cls[c]].cpu().numpy()
        keep = []
        for g, t, q in zip(v, top, p2):
            need1, need2 = (0.9, 0.9) if c in SIMPLE else (0.85, 0.7) if kind_of(c) == "punct" else (0.6, 0.5)
            if t == cls[c] and q >= need2 and g["p"] >= need1:
                g = dict(g)
                g["p2"] = float(q)
                keep.append(g)
        if keep:
            out[c] = keep
    pickle.dump(out, open(P.chars, "wb"))
    zh = {c: len(v) for c, v in out.items() if is_cjk(c)}
    print(f"harvest: {n_in} candidates -> {sum(map(len, out.values()))} kept by both recognisers; "
          f"Chinese {len(zh)} distinct / {sum(zh.values())} samples; other: "
          + " ".join(f"{c}{len(v)}" for c, v in sorted(out.items(), key=lambda x: -len(x[1])) if not is_cjk(c))[:400],
          flush=True)


def st_style(P, a):
    from p3.homework import style
    style(Namespace(pages=P.pages, recog=a.recog, max_merge=8, w_geo=0.3, char_cost=1.0, out_style=P.style))


def _complexity(strokes):
    return len(strokes)


def st_kit(P, a):
    from bench.b1_cross import render
    from p2.user import page_style
    chars = pickle.load(open(P.chars, "rb"))
    hs = pickle.load(open(P.style, "rb"))
    page_file = [pg["file"] for pg in pickle.load(open(P.pages, "rb"))]
    files = sorted(set(page_file))

    def conf(g):
        return min(g["p"], g.get("p2", g["p"]))
    train = {c: [g for g in v if not held_file(g["file"], files)] for c, v in chars.items()}
    # SDT style references: 15 distinct, confident, moderately complex Chinese characters
    cand = []
    for c, v in train.items():
        if not is_cjk(c) or c in SIMPLE:
            continue
        for g in v:
            if 4 <= _complexity(g["strokes"]) <= 14 and conf(g) >= 0.9:
                cand.append((conf(g), c, g))
    cand.sort(key=lambda x: -x[0])
    kit_zh, seen = [], set()
    for _, c, g in cand:
        if c not in seen:
            kit_zh.append((c, g["strokes"]))
            seen.add(c)
        if len(kit_zh) == 15:
            break
    if len(kit_zh) < 15:
        print(f"kit: only {len(kit_zh)} confident complex Chinese characters for the style reference", flush=True)

    def best(c, k, need=0.0):
        v = sorted((g for g in train.get(c, []) if conf(g) >= need), key=lambda g: -conf(g))
        return [(c, g["strokes"]) for g in v[:k]]
    kit_digits = [x for d in "0123456789" for x in best(d, 3)]
    if not any(c == "1" for c, _ in kit_digits):
        # the recognisers read a lone vertical stroke as l or I rather than 1: in a person's own
        # pages these are the same shape, so take single near-vertical strokes from those classes
        def straight(s):
            L = np.hypot(*np.diff(s, axis=0).T).sum()
            return L <= 1.08 * np.hypot(*(s[-1] - s[0])) and np.ptp(s[:, 1]) > 4 * max(np.ptp(s[:, 0]), 1e-6)
        ones = sorted((g for c in "I|l" for g in train.get(c, []) if len(g["strokes"]) == 1 and straight(g["strokes"][0])),
                      key=lambda g: -conf(g))
        kit_digits += [("1", g["strokes"]) for g in ones[:3]]
    kit_letters = [x for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                   if c not in AMBIG for x in best(c, 3, 0.8)]
    kit_ops, kit_ops_latex = [], []
    for c, (page_ch, latex) in OPS.items():
        for _, s in best(c, 2, OPS_NEED_P):
            kit_ops.append((page_ch, s))
            kit_ops_latex.append((latex, s))
    # held-out rows: characters from the held files, the same record format as the kit rows
    held = [r for r in hs["rows"] if held_file(page_file[r["page"]], files)]
    zh_from = "own"
    if len(kit_zh) < 3:
        # P11: homework without Chinese (English only): Chinese references from the nearest preset,
        # whose prebuilt library st_pools copies (p11.build.nearest_preset)
        from p11.build import nearest_preset
        zh_from, feat = nearest_preset({"kit_box_digits": kit_digits})
        kit_zh = pickle.load(open(f"data/p3/{zh_from}/kit.pkl", "rb"))["kit_zh"]
        print(f"kit: no Chinese in the homework; Chinese from {zh_from} ({feat})", flush=True)
    zh_imgs = [render(s, width=1) for _, s in kit_zh]
    user = {
        "zh_style": np.stack([zh_imgs[i % len(zh_imgs)] for i in range(15)]).astype(np.uint8),
        "zh_from": zh_from,
        "kit_zh": kit_zh, "kit_digits": kit_digits, "kit_box_digits": kit_digits, "kit_line_digits": [],
        "kit_letters": kit_letters, "kit_ops": kit_ops, "kit_ops_latex": kit_ops_latex,
        "style": hs["style"], "paper": hs["paper"], "kit_rows": [], "held_rows": held,
        "lines": {"ln": [], "ho": []}, "missing": [],
        "held_chars": {c: [g["strokes"] for g in v if held_file(g["file"], files)] for c, v in chars.items()},
        "files": files,
    }
    pickle.dump(user, open(P.kit, "wb"))
    from PIL import Image
    tiles = [render(s, size=72) for _, s in kit_zh + kit_digits + kit_letters + kit_ops]
    cols = 15
    rows = [np.concatenate(tiles[i:i + cols] + [np.full((72, 72), 255, np.uint8)] * (cols - len(tiles[i:i + cols])), 1)
            for i in range(0, len(tiles), cols)]
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(P.runs, "kit.png"))
    print(f"kit: Chinese refs {''.join(c for c, _ in kit_zh)}; digits {len(kit_digits)} "
          f"({''.join(sorted(set(c for c, _ in kit_digits)))}); letters {len(kit_letters)} "
          f"({''.join(sorted(set(c for c, _ in kit_letters)))}); operators {''.join(sorted(set(c for c, _ in kit_ops)))}; "
          f"files {len(files)} ({sum(held_file(f, files) for f in files)} held out) -> {P.kit}", flush=True)


def st_finetune(P, a):
    import copy
    import torch
    from bench.b1_cross import SDT
    from p2.generate import ZH_CONTENT, best_device, load_sdt, run
    from p3.finetune import jitter, pen_loss, sdt_step_frac, to_seq
    dev = best_device()
    u = pickle.load(open(P.kit, "rb"))
    chars = pickle.load(open(P.chars, "rb"))
    zh_content = pickle.load(open(ZH_CONTENT, "rb"))
    if u.get("zh_from", "own") != "own":
        print("finetune: skipped (no Chinese of the person's own)", flush=True)
        return
    files = u["files"]
    train, test = [], []
    for c, v in chars.items():
        if not is_cjk(c) or c not in zh_content:
            continue
        for g in v:
            (test if held_file(g["file"], files) else train).append((c, g["strokes"]))
    rng = np.random.default_rng(0)
    if len(test) > 200:
        test = [test[i] for i in rng.choice(len(test), 200, replace=False)]
    model = load_sdt("configs/CHINESE_CASIA.yml", os.path.join(SDT, "model_zoo/Chinese/checkpoint-iter199999.pth"))
    probe = sorted(zh_content)[:200]
    step_frac = sdt_step_frac({c: [s] for c, s in run(model, u["zh_style"], zh_content, probe[:64], 0.45, 120, 0).items()})
    style15 = torch.tensor(u["zh_style"][:, None] / 255.0, dtype=torch.float32, device=dev)

    def style_pair():
        return torch.cat([style15, style15[torch.randperm(15, device=dev)]], 0)[None]
    for p in model.parameters():
        p.requires_grad = False
    params = [p for m in (model.wri_decoder, model.gly_decoder, model.SeqtoEmb, model.EmbtoSeq) for p in m.parameters()]
    for p in params:
        p.requires_grad = True
    opt = torch.optim.Adam(params, lr=a.lr)
    cont = lambda cs: torch.stack([torch.tensor(zh_content[c][None] / 255.0, dtype=torch.float32) for c in cs]).to(dev)
    test_seqs = [to_seq(s, step_frac) for _, s in test]

    def test_loss():
        model.eval()
        with torch.no_grad():
            tot = 0.0
            for i in range(0, len(test), 50):
                tot += float(pen_loss(model, style_pair(), test_seqs[i:i + 50], cont([c for c, _ in test[i:i + 50]]), dev)) * len(test[i:i + 50])
            return tot / len(test)
    best, best_state, curve = test_loss(), copy.deepcopy(model.state_dict()), []
    print(f"finetune: train {len(train)}, test {len(test)} (held-out files); step 0 test {best:.3f}", flush=True)
    for step in range(1, a.steps + 1):
        model.train()
        for mod in (model.Feat_Encoder, model.content_encoder, model.base_encoder):
            mod.eval()
        idx = rng.choice(len(train), min(a.batch, len(train)), replace=False)
        seqs = [to_seq(jitter(train[i][1], rng), step_frac) for i in idx]
        loss = pen_loss(model, style_pair(), seqs, cont([train[i][0] for i in idx]), dev)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 250 == 0:
            tl = test_loss()
            curve.append([step, float(loss.detach()), tl])
            print(f"step {step} train {float(loss.detach()):.3f} test {tl:.3f}", flush=True)
            if tl < best:
                best, best_state = tl, copy.deepcopy(model.state_dict())
    torch.save({k: v.cpu() for k, v in best_state.items()}, P.sdt)
    json.dump({"curve": curve, "best_test": best, "n_train": len(train), "n_test": len(test), "step_frac": step_frac},
              open(os.path.join(P.runs, "finetune.json"), "w"))


def st_pools(P, a):
    import torch
    from bench.b1_cross import EN, render
    from bench.b2_pot import load_recog
    from p2.generate import filter_variants, load_sdt, run
    from p2.pools import ALNUM
    from p3.generate import guarded_pool
    u = pickle.load(open(P.kit, "rb"))
    chars = pickle.load(open(P.chars, "rb"))
    own_cjk, own_alnum = {}, {}
    for c, v in chars.items():
        for g in v:
            direct = g["p"] >= 0.95 or g.get("p2", 0) >= 0.9 and g["p"] >= 0.9
            if is_cjk(c) and direct:
                own_cjk.setdefault(c, []).append(_tidy(g["strokes"]))
            elif c.isascii() and c.isalnum() and c not in AMBIG and direct:
                own_alnum.setdefault(c, []).append(_tidy(g["strokes"]))
    en_content = pickle.load(open(f"{EN}/English_content.pkl", "rb"))
    en_chars = sorted(c for c in ALNUM if c in en_content)
    en = load_sdt("configs/English_CASIA.yml", "data/sdt_en/checkpoint-iter91999.pth")
    refs = [s for _, s in u["kit_letters"]] + [s for _, s in u["kit_digits"]] or [s for _, s in u["kit_zh"]]
    imgs = [render(s, width=1) for s in refs]
    style = np.stack([imgs[i % len(imgs)] for i in range(15)]).astype(np.uint8)
    out = {"x": {"cjk": {}, "en": {c: [] for c in en_chars}}}
    for v in range(6):
        for c, s in run(en, style, en_content, en_chars, 0.45, 120, seed=v).items():
            out["x"]["en"][c].append(s)
    del en
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    filter_variants(out, a.recog, keep_p=0.5, top1=True)
    rec, cls = load_recog(a.recog)
    rng = np.random.default_rng(0)
    own_warp = guarded_pool(list(u["kit_digits"]) + list(u["kit_letters"]), rec, cls, rng)
    for c, v in own_alnum.items():              # the person's other samples as they are (they already vary)
        own_warp[c] = list(own_warp.get(c, [])) + v
    ops_warp = guarded_pool([(c, s) for c, s in u["kit_ops"]], rec, cls, rng)
    lat = {pc: latex for pc, latex in OPS.values()}
    pre_cjk = {}
    if u.get("zh_from", "own") != "own":                  # English-only homework: the preset's Chinese library
        pre_cjk = pickle.load(open(f"data/p3/{u['zh_from']}/gen.pkl", "rb"))["cjk"]
    gen = {"cjk": pre_cjk, "en": out["x"]["en"], "own_cjk": own_cjk, "own_warp": own_warp, "ops_warp": ops_warp,
           "ops_latex": {lat[c]: v for c, v in ops_warp.items() if c in lat}}
    pickle.dump(gen, open(P.gen, "wb"))
    # operator names written joined (cos, sin): spotted as whole words; their letters fill c, o, s
    from p3.words import add_to_gen, sheet, spot
    found = spot(pickle.load(open(P.pages, "rb")), a.recog)
    sheet(found, os.path.join(P.runs, "words.png"))
    print("words / letters from words:", add_to_gen(os.path.basename(P.d), found), flush=True)
    from p3.words import add_digits_to_gen, context_digits
    print("context 1/0:", add_digits_to_gen(os.path.basename(P.d), context_digits(pickle.load(open(P.pages, "rb")), a.recog)),
          flush=True)
    gen = pickle.load(open(P.gen, "rb"))
    print(f"pools: own Chinese {len(own_cjk)} characters / {sum(map(len, own_cjk.values()))} samples; own "
          f"letters/digits {''.join(sorted(own_warp))}; own operators {''.join(sorted(ops_warp))}", flush=True)


def _tidy(strokes):
    """Drop small strokes far from the character's main body (neighbouring punctuation that the
    homework segmentation carried in)."""
    if len(strokes) < 3:
        return strokes
    P = np.concatenate(strokes)
    lo, hi = np.percentile(P, 10, 0), np.percentile(P, 90, 0)
    size = max(*(hi - lo), 1e-6)
    keep = []
    for s in strokes:
        c = s.mean(0)
        ext = np.ptp(s, 0).max()
        out = np.maximum(lo - c, 0).max() + np.maximum(c - hi, 0).max()
        if ext < 0.15 * size and out > 0.35 * size:
            continue
        keep.append(s)
    return keep or strokes


def st_measure(P, a):
    """Irregularity targets of the real pages, measured exactly as p3.demo / p5 calibration will
    measure the generated ones."""
    from p3.formula_loose import real_from, summary as loose_summary
    from p3.fractions import find_fractions, summary as frac_summary
    from p3.irregular import row_stats
    hs = pickle.load(open(P.style, "rb"))
    rows = defaultdict(list)
    for r in hs["rows"]:
        rows[(r["page"], r["line"])].append(r)
    out = {"rows": row_stats(rows)}
    pages = pickle.load(open(P.pages, "rb"))
    fr = []
    for pg in pages:
        fr += find_fractions(pg["strokes"])
    out["fractions"] = frac_summary(fr)
    sc, rt, mx = real_from(pages, hs)
    out["loose"] = {"sup": loose_summary([x for x in sc if x["kind"] == "sup"], ("size", "raise", "gapx")),
                    "sub": loose_summary([x for x in sc if x["kind"] == "sub"], ("size", "raise", "gapx")),
                    "root": loose_summary(rt, ("tick", "bar_tilt", "over", "clear", "height_ratio")),
                    "matrix": loose_summary(mx, ("row_sd", "col_sd", "bracket"))}
    src = os.path.join(P.d, "source.txt")
    pdfs = a.pdfs or (open(src).read().strip() if os.path.exists(src) else None)
    out["pen_mm"] = pen_width_mm(pdfs) if pdfs else float("nan")
    out["pen_px"] = out["pen_mm"] * 300 / 25.4 if np.isfinite(out["pen_mm"]) else 4.0
    json.dump(out, open(P.targets, "w"), indent=1)
    print("measure:", json.dumps(out)[:1500], flush=True)


def pen_width_mm(pdfs, n_pages=30):
    """Median ink width: for a filled stroke outline, 2 x area / perimeter (a long thin shape)."""
    import glob
    import fitz
    from p3.homework import page_paths
    files = sorted(glob.glob(os.path.join(pdfs, "*.pdf")))
    rng = np.random.default_rng(0)
    w = []
    for f in rng.permutation(files)[:n_pages]:
        doc = fitz.open(f)
        ink, _ = page_paths(doc[int(rng.integers(doc.page_count))])
        for rings in ink:
            r = max(rings, key=len)
            per = np.hypot(*np.diff(np.vstack([r, r[:1]]), axis=0).T).sum()
            area = 0.5 * abs(np.dot(r[:, 0], np.roll(r[:, 1], 1)) - np.dot(r[:, 1], np.roll(r[:, 0], 1)))
            if per > 4.0:
                w.append(2 * area / per)
    return float(np.median(w)) if w else float("nan")


FUN = {"extract": st_extract, "harvest": st_harvest, "style": st_style, "kit": st_kit, "finetune": st_finetune,
       "pools": st_pools, "measure": st_measure}
DONE = {"extract": "pages", "harvest": "chars", "style": "style", "kit": "kit", "finetune": "sdt", "pools": "gen",
        "measure": "targets"}


def prepare(a):
    P = Paths(a.name)
    if a.pdfs:
        open(os.path.join(P.d, "source.txt"), "w").write(os.path.abspath(a.pdfs))
    first_redo = min((STAGES.index(s) for s in a.redo), default=len(STAGES))
    for i, s in enumerate(STAGES):
        if a.only and s not in a.only:
            continue
        if s == "finetune" and getattr(a, "mode", "quality") == "fast":
            print("[finetune] skipped (fast mode: the base SDT model with the person's 15 references)", flush=True)
            continue
        if i < first_redo and os.path.exists(getattr(P, DONE[s])):
            print(f"[{s}] cached", flush=True)
            continue
        print(f"[{s}] ...", flush=True)
        FUN[s](P, a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare"])
    ap.add_argument("--pdfs")
    ap.add_argument("--name", required=True)
    ap.add_argument("--procs", type=int, default=48)
    ap.add_argument("--redo", nargs="*", default=[], choices=STAGES)
    ap.add_argument("--only", nargs="*", default=[], choices=STAGES)
    ap.add_argument("--recog", default="runs/b2/recog.pt")
    ap.add_argument("--recog-eval", default="runs/b2/recog_eval.pt")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--mode", default="quality", choices=["fast", "quality"],
                    help="fast: no fine-tuning (minutes); quality: SDT fine-tuned on the person's characters")
    a = ap.parse_args()
    prepare(a)


if __name__ == "__main__":
    main()
