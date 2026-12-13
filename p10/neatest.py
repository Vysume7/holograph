"""P10: the neatest preset (最工整). The user, after the neat family: "neater now, but not yet the
neatest one I imagined" -- a carefully copied-out homework, near regular script: every character
upright and complete (strokes not joined), all the same size, the baseline nearly straight, even
gaps; formulas and digits as tidy. Still handwriting, not a font.

On top of the tidy presets (p10.tidy) -- all preset-specific, the other presets are untouched:
  source writers   the most extreme neat writers (p10.add, "neatest")
  glyph drafts     SDT sampled closer to its mean (temp 0.3, not 0.45), 24 drafts per character;
                   of those the recogniser reads at p >= 0.95, the ones with the most complete
                   strokes (stroke count against the 75th percentile of the 720 CASIA writers for
                   that character, data/p10/ref_strokes.json): joined strokes are what makes a
                   hand look hurried
  shape            drafts not squashed or stretched against the character's usual width / height
                   (CASIA median), then pulled half way toward a square box (regular script)
  slant            every glyph (Chinese, letters, digits, symbols) sheared to SLANT_KEEP of its
                   own slant: nearly upright, each still a little different
  letters, digits  SDT's English model draws hooked 1s, E like 6, crossed z for every preset, and the
                   source writers' own samples are no better (a 4 like a flag, X like a tick); the
                   neatest takes, for each letter and digit, the two plainest samples among ~25 neat
                   CASIA writers (its source writers and candidates): closest to the mean picture
                   of the character over MathWriting's writers, and read by the recogniser. So no
                   class shows one person's alphabet; warped copies at a smaller amplitude (0.03,
                   not 0.06), deslanted like the rest
  page             kit["style"]["steady"] scales the small per-glyph and per-row jitters of the page
                   writer (rotation, shear, height, row drift, formula glyphs; p2.page); the
                   irregularity knob at MESSY of the source writers' level (p3.messy: size, baseline,
                   gaps, row tilt, fractions and scripts move toward the tidy-writer values)

  python -m p10.neatest --setup                 # after p10.build + p3.calibrate (GPU)
  python -m p10.neatest --letters                # letters and digits (after --setup)
  python -m p10.neatest --library               # the 3500-character library with the selection above
  python -m p10.neatest --measure neat neat_square neatest   # page regularity -> runs/p10/neatest_measure.json
"""
import argparse
import json
import math
import os
import pickle

import numpy as np

NAME = "neatest"
TEMP, VARIANTS, KEEP_P, MAX_KEEP = 0.3, 24, 0.95, 8
SLANT_KEEP, STEADY, MESSY, SQUARE = 0.3, 0.35, 0.15, 0.5
TIDY = {"messy": MESSY, "cjk_even": 1.0, "keep_p": KEEP_P, "variants": VARIANTS,
        "temp": TEMP, "full_strokes": True, "slant_keep": SLANT_KEEP, "square": SQUARE}
REF = "data/p10/ref_strokes.json"


def slant_of(strokes):
    from bench.b2_text import char_features
    s = char_features(strokes)["slant"]
    return s if np.isfinite(s) else 0.0


def deslant(strokes, keep=SLANT_KEEP, slant=None):
    """shear about the glyph's middle so its slant becomes keep x its own (y down, + = top to the right)"""
    if not strokes:
        return strokes
    a = math.radians((slant_of(strokes) if slant is None else slant) * (1 - keep))
    P = np.concatenate(strokes)
    yc = (P[:, 1].min() + P[:, 1].max()) / 2
    t = math.tan(a)
    out = []
    for s in strokes:
        q = np.array(s, np.float64, copy=True)
        q[:, 0] += t * (q[:, 1] - yc)
        out.append(q)
    return out


_ref = None


def _refs(ch):
    global _ref
    if _ref is None:
        _ref = json.load(open(REF)) if os.path.exists(REF) else {}
    return _ref.get(ch)


def ref_strokes(ch):
    r = _refs(ch)
    return r[1] if r else None


def ref_aspect(ch):
    r = _refs(ch)
    return r[3] if r and len(r) > 3 else None


def log_aspect(strokes):
    P = np.concatenate(strokes)
    return math.log(max(np.ptp(P[:, 0]), 1e-6) / max(np.ptp(P[:, 1]), 1e-6))


def squarer(strokes, k=SQUARE):
    """pull the character's width / height toward a square box (log aspect x (1 - k)), as in
    regular script every character fills the same square"""
    if not strokes or k <= 0:
        return strokes
    f = math.exp(-k * log_aspect(strokes))
    P = np.concatenate(strokes)
    xc = (P[:, 0].min() + P[:, 0].max()) / 2
    out = []
    for s in strokes:
        q = np.array(s, np.float64, copy=True)
        q[:, 0] = xc + (q[:, 0] - xc) * f
        out.append(q)
    return out


def choose(cjk, rec, cls, keep_p=KEEP_P, keep=SLANT_KEEP, max_keep=MAX_KEEP, square=SQUARE):
    """{ch: [drafts]} -> {ch: [chosen drafts, deslanted]}: read by the recogniser at p >= keep_p as
    the character (at least the best 2); of those, the most complete strokes (within 15% of the
    best), surest first."""
    import torch
    from bench.b1_cross import render
    dev = next(rec.parameters()).device
    out = {}
    for ch, vs in cjk.items():
        vs = [v for v in vs if v]
        if not vs or ch not in cls:
            out[ch] = vs[:2]
            continue
        x = torch.tensor(np.stack([render(v) for v in vs]), device=dev)
        with torch.no_grad():
            P = torch.softmax(rec(x).float(), 1)
        p = P[:, cls[ch]].cpu().numpy()
        top = (P.argmax(1) == cls[ch]).cpu().numpy()
        order = list(np.argsort(-p))
        ok = [i for i in order if p[i] >= keep_p and top[i]]
        if len(ok) < 2:
            ok = order[:2]
        r = ref_strokes(ch)
        if r:
            full = {i: min(len(vs[i]) / r, 1.0) for i in ok}
            best = max(full.values())
            ok2 = [i for i in ok if full[i] >= best - 0.15]
            ok = ok2 if len(ok2) >= 2 else sorted(ok, key=lambda i: -full[i])[:2]
        ra = ref_aspect(ch)
        if ra is not None:                      # not squashed or stretched against the usual shape
            ok2 = [i for i in ok if abs(log_aspect(vs[i]) - ra) <= 0.3]
            ok = ok2 if len(ok2) >= 2 else sorted(ok, key=lambda i: abs(log_aspect(vs[i]) - ra))[:2]
        out[ch] = [squarer(deslant(vs[i], keep), square) for i in ok[:max_keep]]
    return out


def _blurred(strokes):
    from bench.b1_cross import render
    from scipy.ndimage import gaussian_filter
    im = 1.0 - render(strokes).astype(np.float32) / 255.0
    im = gaussian_filter(im, 2.0).ravel()
    return im / (np.linalg.norm(im) + 1e-9)


def letters(name=NAME, amp=0.03, per_class=2, mw_n=300):
    """letters and digits: for each class, of the samples of the source writers and the other
    candidates (p10.add, ~25 neat CASIA writers), the per_class most typical ones -- closest to
    the mean picture of that character over MathWriting's many writers, i.e. the plainest form --
    that the recogniser reads as the class (see above)"""
    import torch
    from bench.b1_cross import render
    from bench.b2_pot import load_recog
    from p2.pools import ALNUM
    from p3.generate import guarded_pool
    from p10.build import _norm
    d = f"data/p3/preset_{name}"
    kit, gen = pickle.load(open(f"{d}/kit.pkl", "rb")), pickle.load(open(f"{d}/gen.pkl", "rb"))
    src = pickle.load(open("data/p10/sources.pkl", "rb"))
    ws = list(src["groups"][name]) + [w for w in src["cands"][name] if w in src["writers"]]
    mw = pickle.load(open("data/p7/mw_symbols_clean.pkl", "rb"))
    rec, cls = load_recog("runs/b2/recog.pt")
    rng = np.random.default_rng(sum(map(ord, name)) * 13)
    chosen, by, typ = {}, {}, {}
    for c in ALNUM:
        cand = [(w, _norm(s)) for w in ws for x, s in src["writers"][w]["alnum"] if x == c and s]
        if not cand or not mw.get(c):
            continue
        ms = mw[c]
        ms = [ms[i] for i in rng.choice(len(ms), min(mw_n, len(ms)), replace=False)]
        proto = np.mean([_blurred(m) for m in ms], 0)
        proto /= np.linalg.norm(proto)
        t = np.array([float(_blurred(s) @ proto) for _, s in cand])
        ok = np.ones(len(cand), bool)
        if c in cls:
            x = torch.tensor(np.stack([render(s) for _, s in cand])).cuda()
            with torch.no_grad():
                P = torch.softmax(rec(x).float(), 1)
            ok = ((P[:, cls[c]] >= 0.5) & (P.argmax(1) == cls[c])).cpu().numpy()
            if ok.sum() < per_class:
                ok[:] = True
        order = [i for i in np.argsort(-t) if ok[i]][:per_class]
        chosen[c] = [deslant(cand[i][1]) for i in order]
        typ[c] = float(t[order[0]])
        for i in order:
            by[cand[i][0]] = by.get(cand[i][0], 0) + 1
    kd = [(c, s) for c in "0123456789" for s in chosen.get(c, [])]
    kl = [(c, s) for c, v in chosen.items() if not c.isdigit() for s in v]
    kit["kit_digits"] = kit["kit_box_digits"] = kd
    kit["kit_letters"] = kl
    gen["en"] = {c: list(v) for c, v in chosen.items()}
    gen["own_warp"] = guarded_pool(kd + kl, rec, cls, rng, amp=amp, n=12)
    kit["preset"]["letters_from"] = {int(w): n for w, n in sorted(by.items(), key=lambda x: -x[1])}
    pickle.dump(kit, open(f"{d}/kit.pkl", "wb"))
    pickle.dump(gen, open(f"{d}/gen.pkl", "wb"))
    print(name, f"letters and digits from {len(by)} writers (most from one: {max(by.values())} of {len(kd) + len(kl)});",
          f"typicality median {np.median(list(typ.values())):.3f}", flush=True)


def setup(name=NAME):
    """tidy keys, page steadiness, and the letters, digits and symbols deslanted (once)"""
    d = f"data/p3/preset_{name}"
    kit, gen = pickle.load(open(f"{d}/kit.pkl", "rb")), pickle.load(open(f"{d}/gen.pkl", "rb"))
    kit["preset"]["tidy"] = dict(TIDY)
    st = dict(kit["style"])
    st["steady"] = STEADY
    if not kit["preset"].get("deslanted"):
        for k in ("slant_cjk", "slant_digit"):
            if np.isfinite(st.get(k, np.nan)):
                st[k] = st[k] * SLANT_KEEP
        for part in ("en", "own_warp", "ops_warp", "ops_latex"):
            gen[part] = {c: [deslant(g) for g in v] for c, v in gen.get(part, {}).items()}
        for part in ("kit_digits", "kit_box_digits", "kit_letters", "kit_ops", "kit_ops_latex"):
            kit[part] = [(c, deslant(s)) for c, s in kit.get(part, [])]
        kit["preset"]["deslanted"] = True
    kit["style"] = st
    pickle.dump(kit, open(f"{d}/kit.pkl", "wb"))
    pickle.dump(gen, open(f"{d}/gen.pkl", "wb"))
    print(name, "tidy", kit["preset"]["tidy"], "steady", st["steady"], f"slant {st.get('slant_cjk', float('nan')):.1f}",
          flush=True)


def generate(name, chars, block=64, save_every=512):
    """Chinese drafts for chars with this preset's blend (base SDT), chosen as above, into gen["cjk"]"""
    import torch
    from bench.b1_cross import SDT
    from bench.b2_pot import load_recog
    from p2.generate import ZH_CONTENT, load_sdt, run
    d = f"data/p3/preset_{name}"
    kit, gen = pickle.load(open(f"{d}/kit.pkl", "rb")), pickle.load(open(f"{d}/gen.pkl", "rb"))
    tidy = kit["preset"].get("tidy", TIDY)
    zc = pickle.load(open(ZH_CONTENT, "rb"))
    chars = [c for c in chars if c in zc]
    m = load_sdt("configs/CHINESE_CASIA.yml", os.path.join(SDT, "model_zoo/Chinese/checkpoint-iter199999.pth"))
    rec, cls = load_recog("runs/b2/recog.pt")
    rec.eval()
    for a in range(0, len(chars), save_every):
        part = chars[a:a + save_every]
        o = {c: [] for c in part}
        for v in range(tidy.get("variants", VARIANTS)):
            for b in range(0, len(part), block):
                for c, s in run(m, kit["zh_style"], zc, part[b:b + block], tidy.get("temp", TEMP), 120, seed=v).items():
                    o[c].append(s)
        gen["cjk"].update(choose(o, rec, cls, tidy.get("keep_p", KEEP_P), tidy.get("slant_keep", SLANT_KEEP),
                                 square=tidy.get("square", 0.0)))
        pickle.dump(gen, open(f"{d}/gen.pkl", "wb"))
        print(f"{name}: {a + len(part)} of {len(chars)}", flush=True)
    del m
    torch.cuda.empty_cache()
    return gen


def measure(names, seeds=4):
    """How regular a preset's written lines are (p10.pages' check sentences, blank paper), Chinese
    characters only, each line's values against the line itself:
      size_cv    sd / mean of the ink height (max side) of the characters
      base_sd    sd of the character bottoms about the line's fitted baseline, in Chinese heights
      gap_cv     sd / mean of the gaps between neighbouring Chinese characters
      slant      median |slant| (deg) and the sd of the slant over the characters
      tilt       median |row tilt| (deg) of the fitted baselines"""
    from bench.b2_text import char_features
    from p3.write import Profile
    from p10.pages import TEXTS
    import p1.formula
    p1.formula.ENGINE = "tex"
    res = {}
    for name in names:
        prof = Profile(f"preset_{name}")
        prof.ensure(set("".join(TEXTS)))
        M = {k: [] for k in ("size_cv", "base_sd", "gap_cv", "tilt")}
        sl = []
        for seed in range(seeds):
            page = prof.page(100 + seed, "blank")
            for t in TEXTS[:6]:
                page.line(t, 0.0)
            by = {}
            for i, g in enumerate(page.glyphs):
                if g.get("kind") == "cjk" and g.get("strokes") and "\u4e00" <= (g.get("ch") or " ")[0] <= "\u9fff":
                    by.setdefault(g["line"], []).append((i, g))
            for ig in by.values():
                if len(ig) < 6:
                    continue
                idx = np.array([i for i, _ in ig])
                gs = [g for _, g in ig]
                B = np.array([[np.concatenate(g["strokes"])[:, k].min() for k in (0, 1)] +
                              [np.concatenate(g["strokes"])[:, k].max() for k in (0, 1)] for g in gs])
                hgt = np.maximum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
                M["size_cv"].append(hgt.std() / hgt.mean())
                cx, bot = (B[:, 0] + B[:, 2]) / 2, B[:, 3]
                a, b = np.polyfit(cx, bot, 1)
                M["base_sd"].append((bot - (a * cx + b)).std() / hgt.mean())
                M["tilt"].append(abs(math.degrees(math.atan(a))))
                gap = B[1:, 0] - B[:-1, 2]
                near = np.diff(idx) == 1                # written one after the other (no comma, number between)
                if near.sum() >= 4:
                    M["gap_cv"].append(gap[near].std() / max(gap[near].mean(), 1e-6))
                for g in gs:
                    sl.append(char_features(g["strokes"])["slant"])
        sl = np.array([x for x in sl if np.isfinite(x)])
        res[name] = {k: float(np.median(v)) for k, v in M.items()}
        res[name].update(slant_abs=float(np.median(np.abs(sl))), slant_sd=float(sl.std()), n_lines=len(M["size_cv"]))
        print(name, {k: round(v, 3) for k, v in res[name].items()}, flush=True)
    os.makedirs("runs/p10", exist_ok=True)
    old = json.load(open("runs/p10/neatest_measure.json")) if os.path.exists("runs/p10/neatest_measure.json") else {}
    old.update(res)
    json.dump(old, open("runs/p10/neatest_measure.json", "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=NAME)
    ap.add_argument("--setup", action="store_true")
    ap.add_argument("--library", action="store_true")
    ap.add_argument("--letters", action="store_true")
    ap.add_argument("--n", type=int, default=3500)
    ap.add_argument("--measure", nargs="*", default=None)
    a = ap.parse_args()
    if a.measure:
        measure(a.measure)
        return
    if a.setup:
        setup(a.name)
    if a.letters:
        letters(a.name)
    if a.library:
        from p10.library import common
        chars = common(a.n)
        gen = generate(a.name, chars)
        print(a.name, "library:", sum(1 for c in chars if gen["cjk"].get(c)), "of", len(chars), flush=True)


if __name__ == "__main__":
    main()
