#!/usr/bin/env python3
"""Fuse vector glyphs from a filled P11 sheet export into an existing personal profile.

Replaces noisy raster-thinned digits/letters/Chinese style references with clean vector strokes
from a filled tablet PDF (or web sheet export), while keeping math symbols/operators or page
measurements already harvested from real homework when those parts of the sheet are blank.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
import pickle
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fuse_profile(
    export_dir: str,
    name: str = "my_hand",
    recog: str = "runs/b2/recog.pt",
    backup_dir: str | None = None,
    clear_cjk: bool = False,
    pen_px: float = 3.2,
    check_png: str | None = None,
) -> dict:
    """Ingest a P11 sheet export and merge its crisp vector glyphs into ``data/p3/<name>``."""
    from bench.b2_consistency import reliable
    from bench.b2_pot import load_recog
    from p11.build import LATEX_ALIAS, PAGE_CH, load
    from p11.sheets import items
    from p3.generate import guarded_pool
    from p3.ingest import build as ingest, check_sheet

    prof_dir = os.path.join(ROOT, "data/p3", name)
    if not os.path.isdir(prof_dir):
        raise FileNotFoundError(f"Profile directory not found: {prof_dir}")

    bak = backup_dir or os.path.join(ROOT, "data/p3", f"{name}_v1_backup")
    if not os.path.exists(bak):
        shutil.copytree(prof_dir, bak)
        print(f"Created backup at {bak}", flush=True)

    meta, docs = load(export_dir)
    u = ingest(docs, recog, its=items(meta["sheet"]))
    if check_png:
        os.makedirs(os.path.dirname(os.path.abspath(check_png)), exist_ok=True)
        check_sheet(u, check_png)
        print(f"Wrote sheet check image -> {check_png}", flush=True)

    kit_path = os.path.join(prof_dir, "kit.pkl")
    gen_path = os.path.join(prof_dir, "gen.pkl")
    calib_path = os.path.join(prof_dir, "calib.json")

    with open(kit_path, "rb") as fh:
        kit = pickle.load(fh)
    with open(gen_path, "rb") as fh:
        gen = pickle.load(fh)

    rec, cls = load_recog(recog)
    rng = np.random.default_rng(0)

    # 1. Digits & letters (pure tablet vectors replace raster-traced alphanumerics)
    sheet_ld = list(u["kit_box_digits"]) + list(u["kit_letters"])
    ld_pool = guarded_pool(sheet_ld, rec, cls, rng) if sheet_ld else {}
    own_warp = dict(gen.get("own_warp", {}))
    for ch, variants in ld_pool.items():
        own_warp[ch] = list(variants)
    gen["own_warp"] = own_warp

    if u["kit_box_digits"]:
        kit["kit_box_digits"] = list(u["kit_box_digits"])
        kit["kit_digits"] = list(u["kit_box_digits"]) + list(u.get("kit_line_digits", []))
    if u["kit_letters"]:
        kit["kit_letters"] = list(u["kit_letters"])

    # 2. Operators & Greek (preserve existing homework ops if sheet ops are blank)
    ops_pool = {}
    if u["kit_ops"]:
        sheet_ops = [(PAGE_CH.get(c, c), s, l) for (c, s), (l, _) in zip(u["kit_ops"], u["kit_ops_latex"])]
        ops_pool = guarded_pool([(c, s) for c, s, _ in sheet_ops], rec, cls, rng)
        lat = {c: l for c, _, l in sheet_ops}
        ops_warp = dict(gen.get("ops_warp", {}))
        ops_latex = dict(gen.get("ops_latex", {}))
        for ch, variants in ops_pool.items():
            ops_warp[ch] = list(variants)
            if ch in lat:
                for lbl in {lat[ch], LATEX_ALIAS.get(lat[ch], lat[ch])}:
                    ops_latex[lbl] = list(variants)
        gen["ops_warp"] = ops_warp
        gen["ops_latex"] = ops_latex

        old_ops = [(c, s) for c, s in kit.get("kit_ops", []) if c not in ops_pool]
        kit["kit_ops"] = old_ops + [(c, s) for c, s, _ in sheet_ops]
        old_lat = [(l, s) for l, s in kit.get("kit_ops_latex", []) if l not in ops_latex]
        sheet_lat = [(LATEX_ALIAS.get(l, l), s) for l, s in u["kit_ops_latex"]] + list(u["kit_ops_latex"])
        kit["kit_ops_latex"] = old_lat + sheet_lat

    # 3. Chinese references & clean tablet own_cjk
    if u["kit_zh"] and u["zh_style"] is not None:
        kit["kit_zh"] = list(u["kit_zh"])
        kit["zh_style"] = u["zh_style"]
        own_cjk: dict[str, list] = defaultdict(list)
        for ch, st in u["kit_zh"]:
            own_cjk[ch].append(st)
        for row in u["kit_rows"]:
            if row["kind"] == "cjk" and reliable(row):
                own_cjk[row["ch"]].append(row["stroke_list"])
        gen["own_cjk"] = dict(own_cjk)

    # 4. Optional clean-base reset (drop raster-finetuned weights and broken CJK cache)
    sdt_path = os.path.join(prof_dir, "sdt_ft.pt")
    if clear_cjk:
        if os.path.exists(sdt_path):
            os.remove(sdt_path)
            print(f"Removed {sdt_path}", flush=True)
        gen["cjk"] = {}

    # 5. Normalize page spacing and pen width
    paper = kit.setdefault("paper", {})
    if paper.get("hc_over_spacing", 0.62) < 0.58:
        paper.update(
            {
                "hc_over_spacing": 0.62,
                "spacing_mm": 8.0,
                "hc_mm": 4.96,
                "bottom_above_rule": 0.08,
                "start_offset_mm": 2.0,
                "n_rows": paper.get("n_rows", 0),
            }
        )

    calib = None
    if os.path.exists(calib_path):
        with open(calib_path, encoding="utf-8") as fh:
            calib = json.load(fh)
        calib["pen_px"] = float(pen_px)
        with open(calib_path, "w", encoding="utf-8") as fh:
            json.dump(calib, fh, indent=1)

    sheet_meta = {
        "sheet": meta["sheet"],
        "how": meta.get("how"),
        "export": os.path.abspath(export_dir),
        "fused_letters_digits": "".join(sorted(ld_pool)),
        "fused_symbols": "".join(sorted(ops_pool)),
        "fused_own_cjk": len(gen.get("own_cjk", {})),
        "cleared_cjk": bool(clear_cjk),
    }
    kit["sheet"] = sheet_meta

    with open(kit_path, "wb") as fh:
        pickle.dump(kit, fh)
    with open(gen_path, "wb") as fh:
        pickle.dump(gen, fh)
    with open(os.path.join(prof_dir, "sheet_profile.json"), "w", encoding="utf-8") as fh:
        json.dump(sheet_meta, fh, ensure_ascii=False, indent=1)

    summary = {
        "own_cjk": len(gen.get("own_cjk", {})),
        "zh_style_shape": list(kit["zh_style"].shape) if kit.get("zh_style") is not None else None,
        "own_warp_chars": "".join(sorted(gen.get("own_warp", {}).keys())),
        "own_warp_count": len(gen.get("own_warp", {})),
        "ops_warp_chars": sorted(gen.get("ops_warp", {}).keys()),
        "cjk_count": len(gen.get("cjk", {})),
        "paper": kit.get("paper"),
        "pen_px": calib["pen_px"] if calib is not None else None,
    }
    print(
        f"{name}: own_cjk={summary['own_cjk']}, zh_style={summary['zh_style_shape']}, "
        f"own_warp={summary['own_warp_count']} ({summary['own_warp_chars']}), "
        f"ops_warp={len(summary['ops_warp_chars'])} ({''.join(summary['ops_warp_chars'])}), "
        f"cjk={summary['cjk_count']}, paper={summary['paper']}, pen_px={summary['pen_px']}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Fuse filled P11 sheet export into an existing Holograph profile.")
    ap.add_argument("--export", required=True, help="Path to data/p11/export/<sheet_name>")
    ap.add_argument("--name", default="my_hand", help="Target profile name under data/p3/")
    ap.add_argument("--recog", default="runs/b2/recog.pt", help="Character recogniser checkpoint")
    ap.add_argument("--backup-dir", default=None, help="Backup folder (defaults to data/p3/<name>_v1_backup)")
    ap.add_argument("--clear-cjk", action="store_true", help="Drop sdt_ft.pt and clear old gen['cjk']")
    ap.add_argument("--pen-px", type=float, default=3.2, help="Pen width to record in calib.json")
    ap.add_argument("--check-png", default=None, help="Optional verification PNG from p3.ingest.check_sheet")
    a = ap.parse_args()

    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

    fuse_profile(
        export_dir=a.export,
        name=a.name,
        recog=a.recog,
        backup_dir=a.backup_dir,
        clear_cjk=a.clear_cjk,
        pen_px=a.pen_px,
        check_png=a.check_png,
    )


if __name__ == "__main__":
    main()
