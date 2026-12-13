"""P3 glyph generation for glyph-sheet users (GPU), like p2.generate but from the sheet kit:

  Chinese   SDT Chinese, style = the 15 boxed characters (rendered like SDT's style images)
  letters   SDT English, style = the user's own letters and digits (15 images); the letters the
            user wrote themselves are used directly (warp pool below), SDT fills in the rest
  own       guarded warp pools (p2.generate.warp_pool) of every own digit, letter and symbol:
            n smooth warps each, redrawn until the recogniser still reads the class (p >= 0.5);
            symbols the recogniser does not know (pi) get unguarded warps

Characters: everything the P2 showcase writes (A32, documents, formula scenes) plus the sheet's
own lines and the P3 demo texts.

  python -m p3.generate --users me                # -> data/p3/gen.pkl[name]
"""
import argparse
import os
import pickle

import numpy as np
import torch

from bench.b1_cross import EN, SDT, render
from p2.generate import ZH_CONTENT, filter_variants, load_sdt, run
from p2.page import warp
from p2.pools import ALNUM
from p3.sheet import OPS, TEXT_CHAR

USERS = "data/p3/users.pkl"
OUT = "data/p3/gen.pkl"
RECOG_ALIAS = {"Σ": "∑", "−": "-"}


def wanted_chars(users):
    from p1.content_a32 import characters
    from p2.demo import doc_chars
    from p2.scenes import scene_chars
    from p3.demo import p3_chars
    s = set(characters()) | set(doc_chars()) | set(scene_chars()) | set(p3_chars())
    for u in users.values():
        for part in ("ln", "ho"):
            for text, _ in u["lines"][part]:
                s |= set(text)
    return s


def guarded_pool(glyphs, rec, cls, rng, amp=0.06, n=24, tries=8, keep_p=0.5, unguarded_amp=0.04):
    """glyphs [(ch, strokes)] -> {ch: [strokes] * n per sample}"""
    dev = next(rec.parameters()).device
    pool = {}
    for ch, st in glyphs:
        st = [np.asarray(x, np.float64) for x in st]
        c = cls.get(RECOG_ALIAS.get(ch, ch))
        for _ in range(n):
            if c is None:
                pool.setdefault(ch, []).append(warp(st, rng, unguarded_amp))
                continue
            cand = [warp(st, rng, amp) for _ in range(tries)]
            x = torch.tensor(np.stack([render(g) for g in cand]), device=dev)
            with torch.no_grad():
                p = torch.softmax(rec(x).float(), 1)[:, c].cpu().numpy()
            ok = np.flatnonzero(p >= keep_p)
            pool.setdefault(ch, []).append(cand[ok[0]] if len(ok) else cand[int(p.argmax())])
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", nargs="+", required=True)
    ap.add_argument("--variants", type=int, default=6)
    ap.add_argument("--recog", default="runs/b2/recog.pt")
    ap.add_argument("--temp", type=float, default=0.45)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--users-file", default=USERS)
    ap.add_argument("--a32-only", action="store_true", help="only the A32 page characters (ablation runs)")
    args = ap.parse_args()
    all_users = pickle.load(open(args.users_file, "rb"))
    users = {w: u for w, u in all_users.items() if w in args.users or args.users == ["all"]}
    zh_content = pickle.load(open(ZH_CONTENT, "rb"))
    en_content = pickle.load(open(f"{EN}/English_content.pkl", "rb"))
    if args.a32_only:
        from p1.content_a32 import characters
        need = set(characters())
    else:
        need = wanted_chars(users)
    zh_chars = sorted(c for c in need if c in zh_content and "一" <= c <= "鿿")
    en_chars = sorted(c for c in ALNUM if c in en_content)
    print(f"{len(zh_chars)} Chinese, {len(en_chars)} letters/digits", flush=True)
    out = {}
    zh = load_sdt("configs/CHINESE_CASIA.yml", os.path.join(SDT, "model_zoo/Chinese/checkpoint-iter199999.pth"))
    for w, u in users.items():
        out[w] = {"cjk": {c: [] for c in zh_chars}, "en": {c: [] for c in en_chars}}
        for v in range(args.variants):
            for a in range(0, len(zh_chars), 64):
                for c, s in run(zh, u["zh_style"], zh_content, zh_chars[a:a + 64], args.temp, 120, seed=v).items():
                    out[w]["cjk"][c].append(s)
        print(w, "Chinese done", flush=True)
    del zh
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    en = load_sdt("configs/English_CASIA.yml", "data/sdt_en/checkpoint-iter91999.pth")
    for w, u in users.items():
        refs = [s for _, s in u["kit_letters"]] + [s for _, s in u["kit_box_digits"]] + [s for _, s in u["kit_line_digits"]]
        if not refs:
            refs = [s for _, s in u["kit_zh"]]
        imgs = [render(s, width=1) for s in refs]
        style = np.stack([imgs[i % len(imgs)] for i in range(15)]).astype(np.uint8)
        for v in range(args.variants):
            for c, s in run(en, style, en_content, en_chars, args.temp, 120, seed=v).items():
                out[w]["en"][c].append(s)
    del en
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    filter_variants(out, args.recog)
    from bench.b2_pot import load_recog
    rec, cls = load_recog(args.recog)
    rng = np.random.default_rng(0)
    for w, u in users.items():
        out[w]["own_warp"] = guarded_pool(list(u["kit_digits"]) + list(u["kit_letters"]), rec, cls, rng)
        out[w]["ops_warp"] = guarded_pool(list(u["kit_ops"]), rec, cls, rng)
        lat = {TEXT_CHAR.get(c, c): latex for c, latex in OPS}
        out[w]["ops_latex"] = {lat[c]: v for c, v in out[w]["ops_warp"].items() if c in lat}
        print(w, "own pools:", {k: len(v) for k, v in out[w]["own_warp"].items()},
              "symbols:", sorted(out[w]["ops_warp"]), flush=True)
    old = pickle.load(open(args.out, "rb")) if os.path.exists(args.out) else {}
    old.update(out)
    pickle.dump(old, open(args.out, "wb"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
