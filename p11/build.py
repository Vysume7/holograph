"""P11: a filled collection sheet (p11.read export) -> a writing profile in the format p3.auto makes
from PDFs (data/p3/<name>/kit.pkl, gen.pkl, targets.json, then calib.json), so
`python -m p3.write --name <name>` writes in that hand.

  sheet     p3.ingest.build with the sheet's items: boxes -> own Chinese (SDT style references),
            digits, letters (lower and capital), symbols (operators and Greek); natural lines
            aligned -> page-style vector, more own glyphs, irregularity targets; held lines kept
  letters   SDT English styled by the person's own letters and digits; their own written ones
            go first (guarded warp pools, as for PDF profiles)
  Chinese   on demand from SDT with the 15 references (p3.write Profile.ensure), never from a
            preset, unless the sheet has no Chinese (English sheets): then the nearest preset
            (by digit slant and shape) gives the Chinese references and its prebuilt library
  modes     fast:    no fine-tuning, minutes
            quality: SDT Chinese decoders fine-tuned on the sheet's Chinese (boxes + natural lines;
                     the held lines are the test set), as p3.auto does with harvested characters
  then      p3.calibrate fits the irregularity knobs to the natural lines

  python -m p11.build --export data/p11/export/alice --name alice [--mode quality]     # GPU server
"""
import argparse
import glob
import json
import os
import pickle
import subprocess
import sys
from collections import defaultdict

import numpy as np

from p3.auto import Paths
from p11.paper import layout
from p11.sheets import SHEETS, items

LINE_MM = 13.0                       # natural-writing band height on the paper sheets (p3.paper.LINE_H)
LATEX_ALIAS = {"\\le": "\\leq", "\\ge": "\\geq", "\\ne": "\\neq"}
PAGE_CH = {"−": "-", "Σ": "Σ"}


def load(folder):
    from p3.ingest import load_export
    meta = json.load(open(os.path.join(folder, "meta.json")))
    docs = {k: d for k, d in load_export(folder).items() if k in {x[0] for x in items(meta["sheet"])}}
    return meta, docs


def _digit_shape(digits):
    """median slant and log(width/height) of single digit glyphs (bench.b2_text.char_features)"""
    from bench.b2_text import char_features
    f = [char_features(s) for _, s in digits]
    if not f:
        return np.nan, np.nan
    return (float(np.nanmedian([x["slant"] for x in f])),
            float(np.nanmedian([np.log(x["w"] / max(x["h"], 1e-6)) for x in f])))


def nearest_preset(u):
    """for a person without Chinese: the preset whose digits lean and are shaped most like theirs,
    both measured the same way on single digit glyphs; only presets with a built Chinese library"""
    sl, asp = _digit_shape(u["kit_box_digits"])
    best = None
    for d in sorted(glob.glob("data/p3/preset_*/kit.pkl")):
        g = os.path.join(os.path.dirname(d), "gen.pkl")
        if not os.path.exists(g) or len(pickle.load(open(g, "rb")).get("cjk", {})) < 3000:
            continue
        psl, pasp = _digit_shape(pickle.load(open(d, "rb"))["kit_digits"])
        dist = abs((psl - sl) / 6.0) + abs((pasp - asp) / 0.2)
        if not np.isfinite(dist):
            dist = 99.0
        if best is None or dist < best[0]:
            best = (dist, os.path.basename(os.path.dirname(d)))
    return best[1], {"slant_digit": sl, "aspect_digit": asp}


def finetune(P, train, test, steps=1500, lr=2e-5, batch=24):
    """SDT Chinese decoders on the sheet's own characters (p3.auto.st_finetune on sheet data)"""
    import copy
    import torch
    from bench.b1_cross import SDT
    from p2.generate import ZH_CONTENT, best_device, load_sdt, run
    from p3.finetune import jitter, pen_loss, sdt_step_frac, to_seq
    dev = best_device()
    u = pickle.load(open(P.kit, "rb"))
    zh_content = pickle.load(open(ZH_CONTENT, "rb"))
    train = [(c, s) for c, s in train if c in zh_content]
    test = [(c, s) for c, s in test if c in zh_content] or train[: max(1, len(train) // 5)]
    model = load_sdt("configs/CHINESE_CASIA.yml", os.path.join(SDT, "model_zoo/Chinese/checkpoint-iter199999.pth"))
    probe = sorted(zh_content)[:64]
    step_frac = sdt_step_frac({c: [s] for c, s in run(model, u["zh_style"], zh_content, probe, 0.45, 120, 0).items()})
    style15 = torch.tensor(u["zh_style"][:, None] / 255.0, dtype=torch.float32, device=dev)
    style_pair = lambda: torch.cat([style15, style15[torch.randperm(15, device=dev)]], 0)[None]
    for p in model.parameters():
        p.requires_grad = False
    params = [p for m in (model.wri_decoder, model.gly_decoder, model.SeqtoEmb, model.EmbtoSeq) for p in m.parameters()]
    for p in params:
        p.requires_grad = True
    opt = torch.optim.Adam(params, lr=lr)
    cont = lambda cs: torch.stack([torch.tensor(zh_content[c][None] / 255.0, dtype=torch.float32) for c in cs]).to(dev)
    test_seqs = [to_seq(s, step_frac) for _, s in test]
    rng = np.random.default_rng(0)

    def test_loss():
        model.eval()
        with torch.no_grad():
            return float(pen_loss(model, style_pair(), test_seqs, cont([c for c, _ in test]), dev))
    best, best_state, curve = test_loss(), copy.deepcopy(model.state_dict()), []
    print(f"finetune: train {len(train)}, test {len(test)}; step 0 test {best:.3f}", flush=True)
    for step in range(1, steps + 1):
        model.train()
        for mod in (model.Feat_Encoder, model.content_encoder, model.base_encoder):
            mod.eval()
        idx = rng.choice(len(train), min(batch, len(train)), replace=False)
        loss = pen_loss(model, style_pair(), [to_seq(jitter(train[i][1], rng), step_frac) for i in idx],
                        cont([train[i][0] for i in idx]), dev)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 100 == 0:
            tl = test_loss()
            curve.append([step, float(loss.detach()), tl])
            if tl < best:
                best, best_state = tl, copy.deepcopy(model.state_dict())
    torch.save({k: v.cpu() for k, v in best_state.items()}, P.sdt)
    json.dump({"curve": curve, "best_test": best, "n_train": len(train), "n_test": len(test), "step_frac": step_frac},
              open(os.path.join(P.runs, "finetune.json"), "w"))
    print(f"finetune: best test {best:.3f} ({curve[-1] if curve else ''})", flush=True)


def build(a):
    import torch
    from bench.b1_cross import EN, render
    from bench.b2_consistency import reliable
    from bench.b2_pot import load_recog
    from p2.generate import filter_variants, load_sdt, run
    from p2.pools import ALNUM
    from p3.generate import guarded_pool
    from p3.ingest import build as ingest
    from p3.irregular import row_stats
    meta, docs = load(a.export)
    sheet = meta["sheet"]
    u = ingest(docs, a.recog, its=items(sheet))
    P = Paths(a.name)
    for f in (P.kit, P.gen, P.targets, P.sdt, os.path.join(P.d, "calib.json")):
        if os.path.exists(f):
            os.remove(f)
    rng = np.random.default_rng(0)
    report = {"sheet": sheet, "how": meta.get("how"), "mode": a.mode, "missing": u["missing"]}
    # ---- Chinese: own references, or the nearest preset's for an English sheet
    gen_cjk, own_cjk = {}, defaultdict(list)
    for c, s in u["kit_zh"]:
        own_cjk[c].append(s)
    for r in u["kit_rows"]:
        if r["kind"] == "cjk" and reliable(r):
            own_cjk[r["ch"]].append(r["stroke_list"])
    if u["zh_style"] is None:
        pre, feat = nearest_preset(u)
        kp = pickle.load(open(f"data/p3/{pre}/kit.pkl", "rb"))
        gp = pickle.load(open(f"data/p3/{pre}/gen.pkl", "rb"))
        u["zh_style"], u["kit_zh"] = kp["zh_style"], kp["kit_zh"]
        gen_cjk = gp["cjk"]                       # its prebuilt library: Chinese needs no GPU
        style = dict(kp["style"])
        report.update(chinese_from=pre, digit_features=feat)
        print(f"no Chinese on the sheet: Chinese from {pre} (digits {feat})", flush=True)
    else:
        style = dict(u["style"])
        report["chinese_from"] = "own"
    # ---- letters and digits: SDT English styled by the person's own, their own written ones first
    en_content = pickle.load(open(f"{EN}/English_content.pkl", "rb"))
    en_chars = sorted(c for c in ALNUM if c in en_content)
    refs = [s for _, s in u["kit_letters"]] + [s for _, s in u["kit_digits"]]
    imgs = [render(s, width=1) for s in refs]
    en_style = np.stack([imgs[i % len(imgs)] for i in rng.permutation(max(15, len(imgs)))[:15] % len(imgs)]).astype(np.uint8)
    en = load_sdt("configs/English_CASIA.yml", "data/sdt_en/checkpoint-iter91999.pth")
    out = {"x": {"cjk": {}, "en": {c: [] for c in en_chars}}}
    for v in range(6):
        for c, s in run(en, en_style, en_content, en_chars, 0.45, 120, seed=v).items():
            out["x"]["en"][c].append(s)
    del en
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    filter_variants(out, a.recog, keep_p=0.5, top1=True)
    rec, cls = load_recog(a.recog)
    own_warp = guarded_pool(list(u["kit_digits"]) + list(u["kit_letters"]), rec, cls, rng)
    kit_ops = [(PAGE_CH.get(c, c), s) for c, s in u["kit_ops"]]
    ops_warp = guarded_pool(kit_ops, rec, cls, rng)
    lat = {}
    for (c, s), (l, _) in zip(kit_ops, u["kit_ops_latex"]):
        lat[c] = l
    ops_latex = {}
    for c, v in ops_warp.items():
        if c in lat:
            ops_latex[lat[c]] = v
            if lat[c] in LATEX_ALIAS:
                ops_latex[LATEX_ALIAS[lat[c]]] = v
    # ---- size on the page: paper and PDF sheets know the natural lines' size in mm
    zh_h = [r["h"] for r in u["kit_rows"] if r["kind"] == "cjk" and reliable(r)]
    hc_mm = float(np.median(zh_h)) / 100.0 * LINE_MM if (zh_h and meta.get("how") in ("pdf", "photo")) else float("nan")
    hcs = 0.66
    kit = {"zh_style": u["zh_style"], "kit_zh": u["kit_zh"], "kit_digits": u["kit_digits"], "kit_box_digits": u["kit_box_digits"],
           "kit_line_digits": u["kit_line_digits"], "kit_letters": u["kit_letters"], "kit_ops": kit_ops,
           "kit_ops_latex": [(LATEX_ALIAS.get(l, l), s) for l, s in u["kit_ops_latex"]] + u["kit_ops_latex"],
           "style": style,
           "paper": {"hc_over_spacing": hcs, "bottom_above_rule": 0.08,
                     "spacing_mm": hc_mm / hcs if np.isfinite(hc_mm) else 8.0, "start_offset_mm": 2.0, "n_rows": 0,
                     "hc_mm": hc_mm if np.isfinite(hc_mm) else hcs * 8.0},
           "kit_rows": u["kit_rows"], "held_rows": u["held_rows"], "lines": u["lines"], "missing": u["missing"],
           "held_chars": {}, "files": [],
           "sheet": {"sheet": sheet, "how": meta.get("how"), "export": os.path.abspath(a.export)}}
    gen = {"cjk": gen_cjk, "en": out["x"]["en"], "own_cjk": dict(own_cjk), "own_warp": own_warp, "ops_warp": ops_warp,
           "ops_latex": ops_latex, "words": {}, "label_scale": {}}
    by = defaultdict(list)
    for r in u["kit_rows"]:
        by[(r["page"], r["line"])].append(r)
    for k in by:
        by[k].sort(key=lambda r: r["pos"])
    targets = {"rows": row_stats(by) if by else {"n_rows": 0}, "fractions": {"n": 0},
               "loose": {"sup": {}, "sub": {}, "root": {}, "matrix": {}}, "pen_px": a.pen_px}
    pickle.dump(kit, open(P.kit, "wb"))
    pickle.dump(gen, open(P.gen, "wb"))
    json.dump(targets, open(P.targets, "w"), indent=1)
    report.update(own_chinese=len(own_cjk), own_letters_digits="".join(sorted(own_warp)), own_symbols="".join(sorted(ops_warp)),
                  aligned_rows=len(u["kit_rows"]), hc_mm=hc_mm)
    print(f"{a.name}: own Chinese {len(own_cjk)}; own letters/digits {''.join(sorted(own_warp))}; "
          f"own symbols {''.join(sorted(ops_warp))}; natural-line characters {len(u['kit_rows'])}", flush=True)
    # ---- quality: fine-tune SDT on the sheet's Chinese (held lines as the test set)
    if a.mode == "quality" and report["chinese_from"] == "own":
        train = [(c, s) for c, v in own_cjk.items() for s in v]
        test = [(r["ch"], r["stroke_list"]) for r in u["held_rows"] if r["kind"] == "cjk" and reliable(r)]
        finetune(P, train, test, steps=a.steps)
    json.dump(report, open(os.path.join(P.d, "sheet_profile.json"), "w"), ensure_ascii=False, indent=1)
    if not a.no_calib and by:
        subprocess.run([sys.executable, "-m", "p3.calibrate", "--name", a.name], check=True)


def merge(a):
    """P11 (2026-11-27): a profile from handwritten homework (p3.auto) plus a filled sheet. Chinese and
    the page style stay the homework's; letters, digits, Greek and symbols the homework gave fewer
    than --min-own samples of come from the sheet (the person's own, instead of SDT English or
    the MathWriting pool). Written as a new profile; the homework profile is not changed."""
    import shutil
    from bench.b2_pot import load_recog
    from p3.generate import guarded_pool
    from p3.ingest import build as ingest
    meta, docs = load(a.export)
    u = ingest(docs, a.recog, its=items(meta["sheet"]))
    src, dst = f"data/p3/{a.base}", f"data/p3/{a.name}"
    if os.path.abspath(src) == os.path.abspath(dst):
        raise SystemExit("--name must differ from --base")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*_before_*"))
    kit = pickle.load(open(f"{dst}/kit.pkl", "rb"))
    gen = pickle.load(open(f"{dst}/gen.pkl", "rb"))
    rng = np.random.default_rng(0)
    rec, cls = load_recog(a.recog)
    # how many real samples the homework gave per character (the warp pools hold 24 warps of each)
    real = {}
    for c, _ in list(kit.get("kit_digits", [])) + list(kit.get("kit_letters", [])):
        real[c] = real.get(c, 0) + 1
    added = {"letters_digits": "", "symbols": ""}
    sheet_ld = [(c, s) for c, s in list(u["kit_box_digits"]) + list(u["kit_letters"]) if real.get(c, 0) < a.min_own]
    pool = guarded_pool(sheet_ld, rec, cls, rng)
    for c, v in pool.items():
        # the sheet's own added to the few homework samples, or instead of SDT-made ones
        gen["own_warp"][c] = (list(gen["own_warp"].get(c, [])) if real.get(c, 0) else []) + list(v)
        added["letters_digits"] += c
    kit["kit_letters"] = list(kit.get("kit_letters", [])) + [(c, s) for c, s in u["kit_letters"] if c in pool]
    kit["kit_digits"] = list(kit.get("kit_digits", [])) + [(c, s) for c, s in u["kit_box_digits"] if c in pool]
    have_ops = {}
    for c, _ in kit.get("kit_ops", []):
        have_ops[c] = have_ops.get(c, 0) + 1
    sheet_ops = [(PAGE_CH.get(c, c), s, l) for (c, s), (l, _) in zip(u["kit_ops"], u["kit_ops_latex"])]
    want = [(c, s, l) for c, s, l in sheet_ops if have_ops.get(c, 0) < a.min_own]
    ops = guarded_pool([(c, s) for c, s, _ in want], rec, cls, rng)
    lat = {c: l for c, _, l in want}
    for c, v in ops.items():
        gen["ops_warp"][c] = v
        for l in {lat[c], LATEX_ALIAS.get(lat[c], lat[c])}:
            gen.setdefault("ops_latex", {})[l] = v
        added["symbols"] += c
    kit["sheet"] = {"sheet": meta["sheet"], "export": os.path.abspath(a.export), "base": a.base, "added": added}
    pickle.dump(kit, open(f"{dst}/kit.pkl", "wb"))
    pickle.dump(gen, open(f"{dst}/gen.pkl", "wb"))
    json.dump({"base": a.base, "sheet": meta["sheet"], "added": added, "min_own": a.min_own},
              open(f"{dst}/sheet_profile.json", "w"), ensure_ascii=False, indent=1)
    print(f"{a.name} = {a.base} + sheet {meta['sheet']}: letters/digits from the sheet {added['letters_digits']}; "
          f"symbols from the sheet {added['symbols']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", default="fast", choices=["fast", "quality"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--pen-px", type=float, default=4.0)
    ap.add_argument("--recog", default="runs/b2/recog.pt")
    ap.add_argument("--no-calib", action="store_true")
    ap.add_argument("--base", default=None, help="a profile from handwritten homework (p3.auto): add the sheet to it")
    ap.add_argument("--min-own", type=int, default=3, help="with --base: use the sheet for characters with fewer real samples")
    a = ap.parse_args()
    (merge if a.base else build)(a)


if __name__ == "__main__":
    main()
