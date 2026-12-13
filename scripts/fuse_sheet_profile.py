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
    from p3.irregular import row_stats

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

    # 3b. Natural/held/formula lines, row targets & finite real-line style metrics
    targets_path = os.path.join(prof_dir, "targets.json")
    if any(u["lines"].values()):
        kit["lines"] = u["lines"]
    if u["kit_rows"]:
        kit["kit_rows"] = u["kit_rows"]
        kit["held_rows"] = u["held_rows"]
        by = defaultdict(list)
        for row in u["kit_rows"]:
            by[(row["page"], row["line"])].append(row)
        for key in by:
            by[key].sort(key=lambda r: r["pos"])
        targets = {}
        if os.path.exists(targets_path):
            with open(targets_path, encoding="utf-8") as fh:
                targets = json.load(fh)
        targets["rows"] = row_stats(by)
        with open(targets_path, "w", encoding="utf-8") as fh:
            json.dump(targets, fh, indent=1)

        style = dict(kit.get("style", {}))
        for k, v in u["style"].items():
            if np.isfinite(v):
                style[k] = float(v) if isinstance(v, (float, np.floating)) else int(v)
        kit["style"] = style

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
        "aligned_kit_rows": len(u["kit_rows"]),
        "aligned_held_rows": len(u["held_rows"]),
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
        "aligned_kit_rows": len(u["kit_rows"]),
        "aligned_held_rows": len(u["held_rows"]),
        "paper": kit.get("paper"),
        "pen_px": calib["pen_px"] if calib is not None else None,
    }
    print(
        f"{name}: own_cjk={summary['own_cjk']}, zh_style={summary['zh_style_shape']}, "
        f"own_warp={summary['own_warp_count']} ({summary['own_warp_chars']}), "
        f"ops_warp={len(summary['ops_warp_chars'])} ({''.join(summary['ops_warp_chars'])}), "
        f"cjk={summary['cjk_count']}, aligned_rows=({summary['aligned_kit_rows']}, {summary['aligned_held_rows']}), "
        f"paper={summary['paper']}, pen_px={summary['pen_px']}",
        flush=True,
    )
    return summary


def polish_profile(
    name: str = "my_hand",
    pen_px: float = 3.15,
    clear_cjk: bool = False,
    hc_over_spacing: float = 0.54,
) -> dict:
    """Clean up noisy scan calibration and enable straight, neat half-line layout settings."""
    import copy
    from p11.build import _digit_shape
    from p3.calibrate import PRIOR_LOOSE

    prof_dir = os.path.join(ROOT, "data/p3", name)
    if not os.path.isdir(prof_dir):
        raise FileNotFoundError(f"Profile directory not found: {prof_dir}")

    kit_path = os.path.join(prof_dir, "kit.pkl")
    gen_path = os.path.join(prof_dir, "gen.pkl")
    calib_path = os.path.join(prof_dir, "calib.json")

    with open(kit_path, "rb") as fh:
        kit = pickle.load(fh)

    if os.path.exists(calib_path):
        with open(calib_path, encoding="utf-8") as fh:
            calib = json.load(fh)
    else:
        calib = {}

    calib["loose"] = copy.deepcopy(PRIOR_LOOSE)
    calib["irreg"] = {
        "size_sd": 0.05,
        "base_sd": 0.015,
        "gap_sd": 0.15,
        "gap_scale": 0.85,
        "tilt_mean": 0.0,
        "tilt_sd": 0.15,
        "start_sd": 0.35,
    }
    calib["pen_px"] = float(pen_px)

    style = dict(kit.get("style", {}))
    sl_d, asp_d = _digit_shape(kit.get("kit_box_digits") or kit.get("kit_digits") or [])
    if not np.isfinite(sl_d):
        sl_d = 6.0
    if not np.isfinite(asp_d):
        asp_d = -0.60

    if style.get("n_slant_cjk", 0) >= 15 and np.isfinite(style.get("slant_cjk", np.nan)):
        sl_c = float(style["slant_cjk"])
        asp_c = float(style["aspect_cjk"]) if np.isfinite(style.get("aspect_cjk", np.nan)) else -0.05
    else:
        sl_c, asp_c = _digit_shape(kit.get("kit_zh") or [])
        if not np.isfinite(sl_c):
            sl_c = 3.5
        if not np.isfinite(asp_c):
            asp_c = -0.05

    if style.get("n_rel_h_digit", 0) >= 5 and np.isfinite(style.get("rel_h_digit", np.nan)):
        rel_h_digit = float(np.clip(style["rel_h_digit"], 0.68, 0.78))
    else:
        rel_h_digit = 0.72

    style.update(
        {
            "slant_cjk": float(sl_c),
            "aspect_cjk": float(asp_c),
            "gap_cjk": 0.16,
            "slant_digit": float(sl_d),
            "aspect_digit": float(asp_d),
            "rel_h_digit": rel_h_digit,
            "gap_digit": 0.14,
            "base_off_digit": -0.08,
            "steady": 0.20,
        }
    )
    kit["style"] = style
    kit["preset"] = {
        "name": name,
        "zh": "我的手写",
        "tidy": {
            "messy": 0.10,
            "cjk_even": 1.0,
            "keep_p": 0.95,
            "variants": 12,
            "temp": 0.28,
            "full_strokes": True,
            "slant_keep": 0.65,
            "square": 0.15,
            "max_keep": 6,
        },
    }
    kit["paper"] = {
        "hc_over_spacing": float(hc_over_spacing),
        "spacing_mm": 8.0,
        "hc_mm": round(8.0 * float(hc_over_spacing), 2),
        "bottom_above_rule": 0.08,
        "start_offset_mm": 2.0,
        "n_rows": kit.get("paper", {}).get("n_rows", 0),
    }

    sdt_path = os.path.join(prof_dir, "sdt_ft.pt")
    cjk_count = None
    if clear_cjk:
        if os.path.exists(sdt_path):
            os.remove(sdt_path)
            print(f"Removed {sdt_path}", flush=True)
        with open(gen_path, "rb") as fh:
            gen = pickle.load(fh)
        gen["cjk"] = {}
        gen_tmp = f"{gen_path}.{os.getpid()}.tmp"
        with open(gen_tmp, "wb") as fh:
            pickle.dump(gen, fh)
        os.replace(gen_tmp, gen_path)
        cjk_count = 0
    elif os.path.exists(gen_path):
        with open(gen_path, "rb") as fh:
            cjk_count = len(pickle.load(fh).get("cjk", {}))

    kit_tmp = f"{kit_path}.{os.getpid()}.tmp"
    with open(kit_tmp, "wb") as fh:
        pickle.dump(kit, fh)
    os.replace(kit_tmp, kit_path)

    calib_tmp = f"{calib_path}.{os.getpid()}.tmp"
    with open(calib_tmp, "w", encoding="utf-8") as fh:
        json.dump(calib, fh, indent=1)
    os.replace(calib_tmp, calib_path)

    res = {
        "pen_px": calib["pen_px"],
        "paper": kit["paper"],
        "style": {k: round(style[k], 3) for k in ("slant_cjk", "aspect_cjk", "slant_digit", "aspect_digit", "gap_cjk", "steady")},
        "tidy": kit["preset"]["tidy"],
        "cjk_count": cjk_count,
    }
    print(
        f"{name}: polished -> pen_px={res['pen_px']}, hc_over_spacing={kit['paper']['hc_over_spacing']} "
        f"(hc_mm={kit['paper']['hc_mm']}), style={res['style']}, tidy={res['tidy']}, cjk={res['cjk_count']}",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Fuse filled P11 sheet export into an existing Holograph profile.")
    ap.add_argument("--export", default=None, help="Path to data/p11/export/<sheet_name>")
    ap.add_argument("--name", default="my_hand", help="Target profile name under data/p3/")
    ap.add_argument("--recog", default="runs/b2/recog.pt", help="Character recogniser checkpoint")
    ap.add_argument("--backup-dir", default=None, help="Backup folder (defaults to data/p3/<name>_v1_backup)")
    ap.add_argument("--clear-cjk", action="store_true", help="Drop sdt_ft.pt and clear old gen['cjk']")
    ap.add_argument("--pen-px", type=float, default=None, help="Pen width in calib.json (default 3.0 with polish, 3.2 otherwise)")
    ap.add_argument("--hc-over-spacing", type=float, default=0.54, help="Chinese height ratio over rule spacing when polishing")
    ap.add_argument("--check-png", default=None, help="Optional verification PNG from p3.ingest.check_sheet")
    ap.add_argument("--polish", action="store_true", help="Also apply layout/calibration polish after fusing")
    ap.add_argument("--polish-only", action="store_true", help="Only polish an existing profile without re-reading an export")
    a = ap.parse_args()

    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

    if not a.polish_only and not a.export:
        ap.error("--export is required unless --polish-only is specified")

    pen_px = a.pen_px if a.pen_px is not None else (3.15 if (a.polish or a.polish_only) else 3.2)

    if not a.polish_only:
        fuse_profile(
            export_dir=a.export,
            name=a.name,
            recog=a.recog,
            backup_dir=a.backup_dir,
            clear_cjk=a.clear_cjk,
            pen_px=pen_px,
            check_png=a.check_png,
        )
    if a.polish or a.polish_only:
        polish_profile(
            name=a.name,
            pen_px=pen_px,
            clear_cjk=a.clear_cjk and a.polish_only,
            hc_over_spacing=a.hc_over_spacing,
        )


if __name__ == "__main__":
    main()
