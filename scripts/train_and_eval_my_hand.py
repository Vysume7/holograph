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


SIMPLE_CJK = set("一二三七八九十丁厂卜人入八几儿了力乃刀又")


def _extract_raw_dict(raw_paths: str | list[str]) -> dict[str, list]:
    paths = [p.strip() for p in raw_paths.split(",")] if isinstance(raw_paths, str) else list(raw_paths)
    merged: dict[str, list] = defaultdict(list)
    for rp in paths:
        if not rp or not os.path.exists(rp):
            continue
        d = pickle.load(open(rp, "rb"))
        for ch, items in d.items():
            merged[ch].extend(items)
    return dict(merged)


def filter_harvest_chars(
    raw_path: str | list[str] = "runs/p3/my_hand_hw_chars_raw.pkl",
    out_path: str = "runs/p3/my_hand_hw_chars_clean.pkl",
    sheet_png: str = "runs/p3/my_hand_hw_clean_sheet.png",
    recog_eval_path: str = "runs/b2/recog_eval.pt",
    ref_path: str = "data/p10/ref_strokes.json",
    max_per_char: int = 12,
    neat_filter: bool = False,
    max_slant: float = 14.0,
    min_stroke_ratio: float = 0.65,
    max_aspect_diff: float = 0.35,
) -> dict:
    """Filter raw harvested PDF characters via dual recognisers and neatness metrics."""
    from collections import Counter
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageDraw
    from bench.b1_cross import render
    from bench.b2_pot import load_recog
    from p10.neatest import log_aspect, slant_of
    from p2.generate import ZH_CONTENT, best_device

    raw = _extract_raw_dict(raw_path)
    zc = pickle.load(open(ZH_CONTENT, "rb"))
    refs = json.load(open(ref_path, encoding="utf-8")) if os.path.exists(ref_path) else {}
    dev = best_device()
    rec_eval, cls_eval = load_recog(recog_eval_path, dev=dev)

    candidates: dict[str, list[dict]] = {}
    for ch, items in raw.items():
        if not ("\u4e00" <= ch <= "\u9fff") or ch not in zc or ch not in cls_eval:
            continue
        need1 = 0.92 if ch in SIMPLE_CJK else 0.85
        ref_info = refs.get(ch)
        med_n = ref_info[0] if ref_info else 0
        ref_a = ref_info[3] if (ref_info and len(ref_info) >= 4) else None
        lo_n = max(2, int(0.35 * med_n)) if med_n >= 4 else 1
        hi_n = max(16, int(2.2 * med_n)) if med_n >= 4 else 30
        cand = []
        for g in items:
            st = g["strokes"] if isinstance(g, dict) else g
            p1 = float(g.get("p", 1.0)) if isinstance(g, dict) else 1.0
            if p1 < need1 or not st or not (lo_n <= len(st) <= hi_n) or len(st) > 30:
                continue
            allp = np.concatenate(st)
            if float(np.ptp(allp[:, 0])) <= 0.0 and float(np.ptp(allp[:, 1])) <= 0.0:
                continue
            try:
                sl = float(slant_of(st))
                la = float(log_aspect(st))
            except Exception:
                continue
            sr = float(len(st) / med_n) if med_n >= 4 else 1.0
            ad = abs(la - ref_a) if ref_a is not None else 0.0
            if neat_filter:
                if abs(sl) > max_slant:
                    continue
                if med_n >= 5 and sr < min_stroke_ratio:
                    continue
                if ad > max_aspect_diff:
                    continue
            cand.append({
                "strokes": st,
                "p": p1,
                "file": g.get("file", "") if isinstance(g, dict) else "",
                "page": g.get("page", -1) if isinstance(g, dict) else -1,
                "slant": sl,
                "stroke_ratio": sr,
                "aspect_diff": ad,
            })
        if cand:
            candidates[ch] = cand

    clean: dict[str, list[dict]] = {}
    for ch, cand in sorted(candidates.items()):
        need2 = 0.90 if ch in SIMPLE_CJK else 0.80
        cid = cls_eval[ch]
        imgs = np.stack([render(g["strokes"]) for g in cand])
        probs = []
        tops = []
        with torch.no_grad():
            for a in range(0, len(imgs), 512):
                logits = rec_eval(torch.tensor(imgs[a:a + 512], device=dev)).float()
                pr = F.softmax(logits, 1)
                tops.append(pr.argmax(1).cpu().numpy())
                probs.append(pr[:, cid].cpu().numpy())
        top_arr = np.concatenate(tops)
        prob_arr = np.concatenate(probs)
        kept = []
        for g, t, p2 in zip(cand, top_arr, prob_arr):
            if int(t) == cid and float(p2) >= need2:
                rec = dict(g)
                rec["p2"] = float(p2)
                sc = min(float(g["p"]), float(p2))
                rec["score"] = sc
                rec["neat_rank"] = sc + 0.15 * min(rec["stroke_ratio"], 1.0) - 0.006 * abs(rec["slant"]) - 0.08 * rec["aspect_diff"]
                kept.append(rec)
        if kept:
            kept.sort(key=lambda r: -r["neat_rank"])
            clean[ch] = kept[:max_per_char]

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as fh:
        pickle.dump(clean, fh)

    total_samples = sum(len(v) for v in clean.values())
    by_file = Counter(g.get("file", "?") for vs in clean.values() for g in vs)
    strict_chars = {
        ch for ch, vs in clean.items()
        if any(abs(g["slant"]) <= 10.0 and g["stroke_ratio"] >= 0.80 and g["score"] >= 0.92 for g in vs)
    }
    strict_samples = sum(
        sum(1 for g in vs if abs(g["slant"]) <= 10.0 and g["stroke_ratio"] >= 0.80 and g["score"] >= 0.92)
        for vs in clean.values()
    )
    print(
        f"Filtered harvest: {len(clean)} distinct CJK chars / {total_samples} samples "
        f"(strict-neat: {len(strict_chars)} chars / {strict_samples} samples, files={dict(by_file)}) -> {out_path}",
        flush=True,
    )

    # Render up to 90 distinct characters with [CASIA Template | Extracted Stroke] side by side,
    # interleaving across source files so all PDFs are inspected
    by_src: dict[str, list[str]] = defaultdict(list)
    for ch in sorted(clean.keys(), key=lambda c: (-clean[c][0]["neat_rank"], -len(clean[c]))):
        by_src[clean[ch][0].get("file", "")].append(ch)
    show = []
    src_lists = [by_src[k] for k in sorted(by_src.keys())]
    idx_s = 0
    while len(show) < 90 and any(idx_s < len(lst) for lst in src_lists):
        for lst in src_lists:
            if idx_s < len(lst) and len(show) < 90:
                show.append(lst[idx_s])
        idx_s += 1

    if show:
        cell = 64
        cols = 6
        tile_w = cell * 2 + 8
        tile_h = cell + 14
        rows_n = (len(show) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * tile_w + 10, rows_n * tile_h + 10), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for idx, ch in enumerate(show):
            r, c = divmod(idx, cols)
            x0, y0 = 5 + c * tile_w, 5 + r * tile_h
            tmpl = Image.fromarray(zc[ch].astype(np.uint8))
            g0 = clean[ch][0]
            mine = Image.fromarray(render(g0["strokes"], size=cell, width=2))
            canvas.paste(tmpl, (x0, y0))
            canvas.paste(mine, (x0 + cell + 2, y0))
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(210, 210, 210))
            draw.rectangle([x0 + cell + 2, y0, x0 + 2 * cell + 1, y0 + cell - 1], outline=(180, 200, 230))
            tag = g0.get("file", "")[:3]
            draw.text((x0 + 2, y0 + cell + 1), f"{tag} s={g0['score']:.2f} sl={abs(g0['slant']):.0f}", fill=(60, 60, 60))
        os.makedirs(os.path.dirname(os.path.abspath(sheet_png)), exist_ok=True)
        canvas.save(sheet_png)
        print(f"Wrote harvested visual sheet ({len(show)} chars) -> {sheet_png}", flush=True)
    return {"distinct": len(clean), "samples": total_samples, "strict_distinct": len(strict_chars), "out_path": out_path, "sheet_png": sheet_png}


def _is_strict_neat(item: dict | list) -> bool:
    if not isinstance(item, dict):
        return True
    return (
        abs(float(item.get("slant", 0.0))) <= 10.0
        and float(item.get("stroke_ratio", 1.0)) >= 0.80
        and float(item.get("score", 1.0)) >= 0.92
    )


def _sample_training_batch(
    rng: np.random.Generator,
    sheet_train: list[tuple[str, list]],
    extra_train: list[tuple[str, list]],
    batch: int,
    sheet_ratio: float,
) -> list[tuple[str, list]]:
    if sheet_ratio > 0.0 and sheet_train and extra_train:
        n_sheet = min(batch, max(1, round(batch * sheet_ratio)))
        n_extra = max(0, batch - n_sheet)
        s_idx = rng.choice(len(sheet_train), n_sheet, replace=n_sheet > len(sheet_train))
        e_idx = rng.choice(len(extra_train), n_extra, replace=n_extra > len(extra_train)) if n_extra > 0 else []
        return [sheet_train[int(i)] for i in s_idx] + [extra_train[int(i)] for i in e_idx]
    pool = sheet_train + extra_train
    idx = rng.choice(len(pool), min(batch, len(pool)), replace=False)
    return [pool[int(i)] for i in idx]


def finetune_profile(
    name: str = "my_hand",
    steps: int = 600,
    lr: float = 1.5e-5,
    weight_decay: float = 1e-4,
    batch: int = 24,
    eval_every: int = 50,
    patience: int = 4,
    extra_chars_path: str | None = None,
    max_per_char: int = 6,
    out_ckpt: str | None = None,
    out_log: str | None = None,
    init_ckpt: str | None = None,
    sheet_ratio: float = 0.0,
    strict_neat: bool = False,
) -> dict:
    """Fine-tune SDT Chinese decoders on pure vector own_cjk (+ harvested PDFs) with held-out early stopping."""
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

    test = [(r["ch"], r["stroke_list"]) for r in kit.get("held_rows", []) if r["kind"] == "cjk" and reliable(r) and r["ch"] in zc and r["stroke_list"]]
    held_char_set = {c for c, _ in test}

    sheet_train = [(c, s) for c, vs in gen.get("own_cjk", {}).items() for s in vs if c in zc and s]
    extra_train: list[tuple[str, list]] = []
    extra_distinct = 0
    if extra_chars_path and os.path.exists(extra_chars_path):
        extra = pickle.load(open(extra_chars_path, "rb"))
        for c, vs in extra.items():
            if not ("\u4e00" <= c <= "\u9fff") or c not in zc or c in held_char_set:
                continue
            added = 0
            for item in vs:
                if strict_neat and not _is_strict_neat(item):
                    continue
                s = item["strokes"] if isinstance(item, dict) else item
                if not s:
                    continue
                extra_train.append((c, s))
                added += 1
                if added >= max_per_char:
                    break
            if added:
                extra_distinct += 1

    train = sheet_train + extra_train
    if not test:
        test = train[: max(1, len(train) // 5)]

    model = load_sdt("configs/CHINESE_CASIA.yml", os.path.join(SDT, "model_zoo/Chinese/checkpoint-iter199999.pth"))
    if init_ckpt and os.path.exists(init_ckpt):
        model.load_state_dict(torch.load(init_ckpt, map_location=dev, weights_only=False))
        print(f"Initialized SDT weights from {init_ckpt}", flush=True)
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
        f"finetune ({dev}): train={len(train)} ({len({c for c, _ in train})} distinct; "
        f"sheet={len(sheet_train)}, extra={len(extra_train)} across {extra_distinct} chars, "
        f"sheet_ratio={sheet_ratio:.2f}, strict_neat={strict_neat}), "
        f"test={len(test)} ({len({c for c, _ in test})} distinct), step_frac={step_frac:.4f}, step 0 test_loss={step0_loss:.4f}",
        flush=True,
    )

    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        for mod in (model.Feat_Encoder, model.content_encoder, model.base_encoder):
            mod.eval()
        batch_items = _sample_training_batch(rng, sheet_train, extra_train, batch, sheet_ratio)
        loss = pen_loss(
            model,
            style_pair(),
            [to_seq(jitter(st, rng), step_frac) for _, st in batch_items],
            cont([ch for ch, _ in batch_items]),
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
    ft_path = out_ckpt or f"runs/p3/{name}_sdt_ft_candidate.pt"
    log_path = out_log or f"runs/p3/{name}_finetune_log.json"
    torch.save(best_state, ft_path)
    summary = {
        "device": str(dev),
        "n_train": len(train),
        "n_train_distinct": len({c for c, _ in train}),
        "n_extra": len(extra_train),
        "n_extra_distinct": extra_distinct,
        "sheet_ratio": sheet_ratio,
        "strict_neat": strict_neat,
        "init_ckpt": init_ckpt,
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
    cand_ckpt: str | None = None,
    prev_ckpt: str | None = None,
    extra_ckpts: list[tuple[str, str]] | None = None,
    out_prefix: str | None = None,
) -> dict:
    """Compare cached/base/previous-FT/extra-FT/candidate-FT glyph quality on held-out + demo chars."""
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

    ft_ckpt = cand_ckpt or f"runs/p3/{name}_sdt_ft_candidate.pt"
    dict_a = {c: gen.get("cjk", {}).get(c) or gen.get("own_cjk", {}).get(c, []) for c in eval_chars}
    dict_b = generate_set(None)
    dict_prev = generate_set(prev_ckpt) if (prev_ckpt and os.path.exists(prev_ckpt)) else {}

    variants_eval = [("B_base_neatest", "Base+", dict_b)]
    if not extra_ckpts and any(dict_a.values()):
        variants_eval.insert(0, ("A_cached", "A:Cached", dict_a))
    if dict_prev:
        variants_eval.append(("C_ft62_neatest", "FT62+", dict_prev))
    for lbl, ck_p in (extra_ckpts or []):
        if os.path.exists(ck_p):
            variants_eval.append((f"E_{lbl}", lbl, generate_set(ck_p)))
    if os.path.exists(ft_ckpt):
        cand_lbl = "S2+" if extra_ckpts else "FT_HW+"
        variants_eval.append(("D_ft_cand_neatest", cand_lbl, generate_set(ft_ckpt)))

    results = {}
    for key, _, d in variants_eval:
        results[key] = {
            "held": _eval_glyph_dict(d, held_chars, rec_eval, cls_eval, dev, real_held=real_held),
            "demo": _eval_glyph_dict(d, demo_chars, rec_eval, cls_eval, dev, real_held=None),
        }

    print("\n=== Benchmark Summary ===", flush=True)
    for key, m in results.items():
        h, dm = m["held"], m["demo"]
        ch_str = f"{h['chamfer']:.4f}" if h["chamfer"] is not None else "n/a"
        print(
            f"{key:18s} | held(n={h['n_chars']}): chamfer={ch_str}, recog_eval={h['recog_eval_acc']*100:.1f}%, strokes={h['avg_strokes']:.2f} "
            f"| demo(n={dm['n_chars']}): recog_eval={dm['recog_eval_acc']*100:.1f}%, strokes={dm['avg_strokes']:.2f}",
            flush=True,
        )

    prefix = out_prefix or f"{name}_benchmark_ab"
    grid_cols = [(lbl, d) for _, lbl, d in variants_eval]
    _save_benchmark_grid(f"out/{prefix}.png", held_chars, demo_chars, real_held, grid_cols)

    os.makedirs("runs/p3", exist_ok=True)
    pickle.dump({k: d for k, _, d in variants_eval}, open(f"runs/p3/{prefix}_variants.pkl", "wb"))
    with open(f"runs/p3/{prefix}.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune SDT on iPad vector Chinese glyphs and run benchmark.")
    ap.add_argument("--name", default="my_hand")
    ap.add_argument("--build-ref-strokes", action="store_true")
    ap.add_argument("--filter-harvest", action="store_true")
    ap.add_argument("--neat-filter", action="store_true")
    ap.add_argument("--max-slant", type=float, default=14.0)
    ap.add_argument("--min-stroke-ratio", type=float, default=0.65)
    ap.add_argument("--max-aspect-diff", type=float, default=0.35)
    ap.add_argument("--raw-chars", default="runs/p3/my_hand_hw_chars_raw.pkl")
    ap.add_argument("--clean-chars", default="runs/p3/my_hand_hw_chars_clean.pkl")
    ap.add_argument("--clean-sheet", default="runs/p3/my_hand_hw_clean_sheet.png")
    ap.add_argument("--finetune", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--extra-chars", default=None)
    ap.add_argument("--max-per-char", type=int, default=6)
    ap.add_argument("--init-ckpt", default=None)
    ap.add_argument("--sheet-ratio", type=float, default=0.0)
    ap.add_argument("--strict-neat", action="store_true")
    ap.add_argument("--out-ckpt", default=None)
    ap.add_argument("--out-log", default=None)
    ap.add_argument("--cand-ckpt", default=None)
    ap.add_argument("--prev-ckpt", default=None)
    ap.add_argument("--extra-ckpt", action="append", default=[], help="Repeatable LABEL=PATH checkpoint to compare")
    ap.add_argument("--out-prefix", default=None)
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
    if a.filter_harvest:
        filter_harvest_chars(
            raw_path=a.raw_chars,
            out_path=a.clean_chars,
            sheet_png=a.clean_sheet,
            max_per_char=max(a.max_per_char, 12),
            neat_filter=a.neat_filter,
            max_slant=a.max_slant,
            min_stroke_ratio=a.min_stroke_ratio,
            max_aspect_diff=a.max_aspect_diff,
        )
    if a.finetune:
        finetune_profile(
            name=a.name,
            steps=a.steps,
            lr=a.lr,
            weight_decay=a.weight_decay,
            batch=a.batch,
            eval_every=a.eval_every,
            patience=a.patience,
            extra_chars_path=a.extra_chars,
            max_per_char=a.max_per_char,
            out_ckpt=a.out_ckpt,
            out_log=a.out_log,
            init_ckpt=a.init_ckpt,
            sheet_ratio=a.sheet_ratio,
            strict_neat=a.strict_neat,
        )
    if a.benchmark:
        parsed_extra = []
        for spec in a.extra_ckpt:
            if "=" in spec:
                lbl, path = spec.split("=", 1)
                parsed_extra.append((lbl.strip(), path.strip()))
        benchmark_profile(
            name=a.name,
            temp=a.temp,
            variants=a.variants,
            keep_p=a.keep_p,
            slant_keep=a.slant_keep,
            square=a.square,
            max_keep=a.max_keep,
            cand_ckpt=a.cand_ckpt,
            prev_ckpt=a.prev_ckpt,
            extra_ckpts=parsed_extra or None,
            out_prefix=a.out_prefix,
        )


if __name__ == "__main__":
    main()
