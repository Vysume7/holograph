#!/usr/bin/env python3
"""Train pure-vector SDT fine-tuning and benchmark A/B/C quality for a personal profile."""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_ref_strokes(out_path: str = "data/p10/ref_strokes.json") -> dict:
    """Build per-character stroke count and aspect-ratio reference stats from tidy presets."""
    from p10.neatest import log_aspect

    sources = ["data/p3/preset_neatest/gen.pkl", "data/p3/preset_neat/gen.pkl"]
    n_strokes: dict[str, list[int]] = defaultdict(list)
    aspects: dict[str, list[float]] = defaultdict(list)

    for fp in sources:
        if not os.path.exists(fp):
            continue
        with open(fp, "rb") as fh:
            gen = pickle.load(fh)
        for ch, vs in gen.get("cjk", {}).items():
            for g in vs:
                if not g:
                    continue
                n_strokes[ch].append(len(g))
                try:
                    aspects[ch].append(float(log_aspect(g)))
                except Exception:
                    pass

    refs = {}
    for ch, ns in sorted(n_strokes.items()):
        las = aspects.get(ch) or [0.0]
        refs[ch] = [
            float(np.median(ns)),
            float(np.percentile(ns, 75)),
            float(np.mean(ns)),
            float(np.median(las)),
        ]

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(refs, fh, ensure_ascii=False)

    mean_p75 = float(np.mean([v[1] for v in refs.values()])) if refs else 0.0
    print(f"Built {out_path}: {len(refs)} characters (mean p75 strokes={mean_p75:.2f})", flush=True)
    return refs


def finetune_profile(
    name: str = "my_hand",
    steps: int = 600,
    lr: float = 1.5e-5,
    weight_decay: float = 1e-4,
    batch: int = 24,
    eval_every: int = 50,
    patience: int = 4,
) -> dict:
    """Fine-tune SDT Chinese decoders on pure vector own_cjk with held-out early stopping."""
    import torch
    from bench.b1_cross import SDT
    from bench.b2_consistency import reliable
    from p2.generate import ZH_CONTENT, best_device, load_sdt
    from p3.finetune import jitter, pen_loss, sdt_step_frac, to_seq

    dev = best_device()
    prof_dir = os.path.join(ROOT, "data/p3", name)
    kit = pickle.load(open(os.path.join(prof_dir, "kit.pkl"), "rb"))
    gen = pickle.load(open(os.path.join(prof_dir, "gen.pkl"), "rb"))
    zc = pickle.load(open(ZH_CONTENT, "rb"))

    train = [(c, s) for c, vs in gen.get("own_cjk", {}).items() for s in vs if c in zc and s]
    test = [(r["ch"], r["stroke_list"]) for r in kit.get("held_rows", []) if r["kind"] == "cjk" and reliable(r) and r["ch"] in zc and r["stroke_list"]]
    if not test:
        test = train[: max(1, len(train) // 5)]

    model = load_sdt("configs/CHINESE_CASIA.yml", os.path.join(SDT, "model_zoo/Chinese/checkpoint-iter199999.pth"))
    step_frac = sdt_step_frac(gen["cjk"]) if gen.get("cjk") else 0.11

    style15 = torch.tensor(kit["zh_style"][:, None] / 255.0, dtype=torch.float32, device=dev)
    eval_perm = torch.tensor([3, 11, 0, 7, 14, 2, 9, 5, 13, 1, 8, 4, 12, 6, 10], device=dev)
    eval_style = torch.cat([style15, style15[eval_perm]], 0)[None]
    style_pair = lambda: torch.cat([style15, style15[torch.randperm(15, device=dev)]], 0)[None]

    for p in model.parameters():
        p.requires_grad = False
    params = [p for mod in (model.wri_decoder, model.gly_decoder, model.SeqtoEmb, model.EmbtoSeq) for p in mod.parameters()]
    for p in params:
        p.requires_grad = True
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    cont = lambda cs: torch.stack([torch.tensor(zc[c][None] / 255.0, dtype=torch.float32) for c in cs]).to(dev)
    test_seqs = [to_seq(s, step_frac) for _, s in test]
    test_cont = cont([c for c, _ in test])
    rng = np.random.default_rng(0)

    def eval_loss() -> float:
        model.eval()
        with torch.no_grad():
            return float(pen_loss(model, eval_style, test_seqs, test_cont, dev))

    step0_loss = eval_loss()
    best_loss = step0_loss
    best_step = 0
    best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    curve = [[0, step0_loss, step0_loss]]
    no_improve = 0
    print(
        f"finetune ({dev}): train={len(train)} ({len({c for c, _ in train})} distinct), "
        f"test={len(test)} ({len({c for c, _ in test})} distinct), step_frac={step_frac:.4f}, step 0 test_loss={step0_loss:.4f}",
        flush=True,
    )

    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        for mod in (model.Feat_Encoder, model.content_encoder, model.base_encoder):
            mod.eval()
        idx = rng.choice(len(train), min(batch, len(train)), replace=False)
        loss = pen_loss(
            model,
            style_pair(),
            [to_seq(jitter(train[i][1], rng), step_frac) for i in idx],
            cont([train[i][0] for i in idx]),
            dev,
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % eval_every == 0:
            tr_l = float(loss.detach())
            te_l = eval_loss()
            curve.append([step, tr_l, te_l])
            improved = te_l < best_loss - 1e-4
            if improved:
                best_loss = te_l
                best_step = step
                best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
                no_improve = 0
            else:
                no_improve += 1
            print(
                f"  step {step:4d} ({(time.time() - t0)/60:.1f}m): train={tr_l:.4f}, test={te_l:.4f} "
                f"(best={best_loss:.4f} @ {best_step}, patience={no_improve}/{patience})",
                flush=True,
            )
            if no_improve >= patience:
                print(f"Early stopping at step {step}; keeping best weights from step {best_step}", flush=True)
                break

    os.makedirs("runs/p3", exist_ok=True)
    ft_path = f"runs/p3/{name}_sdt_ft_candidate.pt"
    log_path = f"runs/p3/{name}_finetune_log.json"
    torch.save(best_state, ft_path)
    summary = {
        "device": str(dev),
        "n_train": len(train),
        "n_test": len(test),
        "step_frac": step_frac,
        "step0_test_loss": step0_loss,
        "best_step": best_step,
        "best_test_loss": best_loss,
        "elapsed_sec": time.time() - t0,
        "curve": curve,
        "checkpoint": ft_path,
    }
    with open(log_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Saved {ft_path} (best_step={best_step}, best_test_loss={best_loss:.4f} vs base {step0_loss:.4f})", flush=True)
    return summary


def _eval_glyph_dict(
    glyphs: dict[str, list],
    chars: list[str],
    rec_eval,
    cls_eval: dict[str, int],
    dev,
    real_held: dict[str, list] | None = None,
) -> dict:
    import torch
    from bench.b1_cross import chamfer, points, render

    rng = np.random.default_rng(0)
    accs, probs, strokes, chamfers = [], [], [], []
    for ch in chars:
        vs = [v for v in glyphs.get(ch, []) if v]
        if not vs:
            continue
        strokes.extend(len(v) for v in vs)
        if ch in cls_eval:
            x = torch.tensor(np.stack([render(v) for v in vs]), device=dev)
            with torch.no_grad():
                P = torch.softmax(rec_eval(x).float(), 1)
            cid = cls_eval[ch]
            accs.extend((P.argmax(1) == cid).cpu().numpy().tolist())
            probs.extend(P[:, cid].cpu().numpy().tolist())
        if real_held and ch in real_held:
            real_pts = [torch.tensor(points(render(r), rng), device=dev) for r in real_held[ch]]
            for v in vs:
                vp = torch.tensor(points(render(v), rng), device=dev)
                chamfers.extend(float(chamfer(vp[None], rp[None])) for rp in real_pts)

    return {
        "n_chars": sum(1 for c in chars if glyphs.get(c)),
        "avg_strokes": float(np.mean(strokes)) if strokes else float("nan"),
        "recog_eval_acc": float(np.mean(accs)) if accs else float("nan"),
        "recog_eval_prob": float(np.mean(probs)) if probs else float("nan"),
        "chamfer": float(np.mean(chamfers)) if chamfers else None,
    }


def _save_benchmark_grid(
    out_png: str,
    held_chars: list[str],
    demo_chars: list[str],
    real_held: dict[str, list],
    cols: list[tuple[str, dict[str, list]]],
) -> None:
    from PIL import Image, ImageDraw
    from bench.b1_cross import render

    cell = 64
    pad_x, pad_y = 6, 4
    header_h = 26
    n_cols = 1 + len(cols)
    rows_top = list(held_chars)
    rows_bot = list(demo_chars[:20])
    sep_h = 22
    total_h = header_h + len(rows_top) * (cell + pad_y) + sep_h + header_h + len(rows_bot) * (cell + pad_y) + 12
    total_w = 24 + n_cols * (cell + pad_x)

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    y = 6
    headers_top = ["Real"] + [lbl for lbl, _ in cols]
    for ci, lbl in enumerate(headers_top):
        draw.text((24 + ci * (cell + pad_x) + 2, y), lbl, fill=(20, 20, 20))
    y += header_h

    for ch in rows_top:
        draw.text((4, y + 24), ch, fill=(50, 50, 50))
        sources = [real_held.get(ch, [])] + [d.get(ch, []) for _, d in cols]
        for ci, vs in enumerate(sources):
            x = 24 + ci * (cell + pad_x)
            if vs:
                im = Image.fromarray(render(vs[0], width=2))
                canvas.paste(im, (x, y))
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(220, 220, 220))
        y += cell + pad_y

    y += sep_h
    headers_bot = ["-"] + [lbl for lbl, _ in cols]
    for ci, lbl in enumerate(headers_bot):
        draw.text((24 + ci * (cell + pad_x) + 2, y), lbl, fill=(20, 20, 20))
    y += header_h

    for ch in rows_bot:
        draw.text((4, y + 24), ch, fill=(50, 50, 50))
        sources = [[]] + [d.get(ch, []) for _, d in cols]
        for ci, vs in enumerate(sources):
            x = 24 + ci * (cell + pad_x)
            if vs:
                im = Image.fromarray(render(vs[0], width=2))
                canvas.paste(im, (x, y))
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(220, 220, 220))
        y += cell + pad_y

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    canvas.save(out_png)
    print(f"Wrote visual benchmark grid -> {out_png}", flush=True)


def benchmark_profile(
    name: str = "my_hand",
    temp: float = 0.28,
    variants: int = 12,
    keep_p: float = 0.95,
    slant_keep: float = 0.80,
    square: float = 0.15,
    max_keep: int = 6,
) -> dict:
    """Compare v4 cached glyphs (A) vs Base+Neatest (B) vs Fine-Tuned+Neatest (C)."""
    import p10.neatest as neatest
    import torch
    from bench.b1_cross import SDT
    from bench.b2_consistency import reliable
    from bench.b2_pot import load_recog
    from p2.generate import ZH_CONTENT, best_device, load_sdt, run
    from p3.write import is_cjk

    neatest._ref = None  # reload newly built data/p10/ref_strokes.json if needed
    dev = best_device()
    prof_dir = os.path.join(ROOT, "data/p3", name)
    kit = pickle.load(open(os.path.join(prof_dir, "kit.pkl"), "rb"))
    gen = pickle.load(open(os.path.join(prof_dir, "gen.pkl"), "rb"))
    zc = pickle.load(open(ZH_CONTENT, "rb"))

    real_held: dict[str, list] = defaultdict(list)
    for r in kit.get("held_rows", []):
        if r["kind"] == "cjk" and reliable(r) and r["ch"] in zc and r["stroke_list"]:
            real_held[r["ch"]].append(r["stroke_list"])
    held_chars = sorted(real_held.keys())

    txt = open("hw/confidence_interval.md", encoding="utf-8").read()
    demo_chars = sorted(c for c in set(txt) if is_cjk(c) and c not in gen.get("own_cjk", {}) and c in zc)
    eval_chars = sorted(set(held_chars) | set(demo_chars))

    rec_filter, cls_filter = load_recog("runs/b2/recog.pt", dev=dev)
    rec_eval, cls_eval = load_recog("runs/b2/recog_eval.pt", dev=dev)

    def generate_set(ckpt_override: str | None) -> dict[str, list]:
        m = load_sdt("configs/CHINESE_CASIA.yml", os.path.join(SDT, "model_zoo/Chinese/checkpoint-iter199999.pth"))
        if ckpt_override:
            m.load_state_dict(torch.load(ckpt_override, map_location=dev, weights_only=False))
        raw = {c: [] for c in eval_chars}
        for v in range(variants):
            for a in range(0, len(eval_chars), 64):
                for c, s in run(m, kit["zh_style"], zc, eval_chars[a:a + 64], temp, 120, seed=v).items():
                    raw[c].append(s)
        del m
        return neatest.choose(raw, rec_filter, cls_filter, keep_p=keep_p, keep=slant_keep, max_keep=max_keep, square=square)

    ft_ckpt = f"runs/p3/{name}_sdt_ft_candidate.pt"
    dict_a = {c: gen.get("cjk", {}).get(c) or gen.get("own_cjk", {}).get(c, []) for c in eval_chars}
    dict_b = generate_set(None)
    dict_c = generate_set(ft_ckpt) if os.path.exists(ft_ckpt) else {}

    results = {}
    for label, d in [("A_v4_cached", dict_a), ("B_base_neatest", dict_b), ("C_ft_neatest", dict_c)]:
        if not d:
            continue
        results[label] = {
            "held": _eval_glyph_dict(d, held_chars, rec_eval, cls_eval, dev, real_held=real_held),
            "demo": _eval_glyph_dict(d, demo_chars, rec_eval, cls_eval, dev, real_held=None),
        }

    print("\n=== A/B/C Benchmark Summary ===", flush=True)
    for label, m in results.items():
        h, dm = m["held"], m["demo"]
        print(
            f"{label:15s} | held(n={h['n_chars']}): chamfer={h['chamfer']:.4f}, recog_eval={h['recog_eval_acc']*100:.1f}%, strokes={h['avg_strokes']:.2f} "
            f"| demo(n={dm['n_chars']}): recog_eval={dm['recog_eval_acc']*100:.1f}%, strokes={dm['avg_strokes']:.2f}",
            flush=True,
        )

    grid_cols = [("A:v4", dict_a), ("B:Base+", dict_b)] + ([("C:FT+", dict_c)] if dict_c else [])
    _save_benchmark_grid(f"out/{name}_benchmark_ab.png", held_chars, demo_chars, real_held, grid_cols)

    os.makedirs("runs/p3", exist_ok=True)
    pickle.dump({"B_base_neatest": dict_b, "C_ft_neatest": dict_c}, open(f"runs/p3/{name}_bench_variants.pkl", "wb"))
    with open(f"runs/p3/{name}_benchmark.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune SDT on iPad vector Chinese glyphs and run A/B/C benchmark.")
    ap.add_argument("--name", default="my_hand")
    ap.add_argument("--build-ref-strokes", action="store_true")
    ap.add_argument("--finetune", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.28)
    ap.add_argument("--variants", type=int, default=12)
    ap.add_argument("--keep-p", type=float, default=0.95)
    ap.add_argument("--slant-keep", type=float, default=0.80)
    ap.add_argument("--square", type=float, default=0.15)
    ap.add_argument("--max-keep", type=int, default=6)
    a = ap.parse_args()

    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

    if a.build_ref_strokes:
        build_ref_strokes()
    if a.finetune:
        finetune_profile(
            name=a.name,
            steps=a.steps,
            lr=a.lr,
            weight_decay=a.weight_decay,
            batch=a.batch,
            eval_every=a.eval_every,
            patience=a.patience,
        )
    if a.benchmark:
        benchmark_profile(
            name=a.name,
            temp=a.temp,
            variants=a.variants,
            keep_p=a.keep_p,
            slant_keep=a.slant_keep,
            square=a.square,
            max_keep=a.max_keep,
        )


if __name__ == "__main__":
    main()
