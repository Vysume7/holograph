#!/usr/bin/env python3
"""Resume / complete Holograph Colab personal profile pipeline cleanly with streaming logs.

Runs ``p3.auto prepare`` (reusing cached stages when ``--force`` is omitted),
``p3.calibrate``, optional full common-CJK pre-generation into ``gen.pkl``, and
packages ``<name>_profile.tar.gz`` (plus ``sdt_ft.pt`` if present) into ``--out-dir``.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBE_CJK = "下中为从代侧信值入公准则区单因均差平式得方有本果查样此由知算结置而表解计间限"


def run_stream(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")


def prepare_clean_base_rebuild(name: str) -> None:
    prof_dir = os.path.join(ROOT, "data/p3", name)
    sdt_path = os.path.join(prof_dir, "sdt_ft.pt")
    if os.path.exists(sdt_path):
        os.remove(sdt_path)
        print(f"Removed {sdt_path} to generate Chinese with clean base SDT", flush=True)

    gen_path = os.path.join(prof_dir, "gen.pkl")
    with open(gen_path, "rb") as fh:
        gen = pickle.load(fh)
    gen["cjk"] = {}
    gen["own_cjk"] = {}
    with open(gen_path, "wb") as fh:
        pickle.dump(gen, fh)
    print("Cleared gen['cjk'] and gen['own_cjk']; kept en/own_warp/ops_warp", flush=True)

    kit_path = os.path.join(prof_dir, "kit.pkl")
    with open(kit_path, "rb") as fh:
        kit = pickle.load(fh)
    paper = kit.setdefault("paper", {})
    if paper.get("hc_over_spacing", 0.62) < 0.58:
        paper.update(
            {
                "hc_over_spacing": 0.62,
                "spacing_mm": 8.0,
                "hc_mm": 4.96,
                "bottom_above_rule": 0.08,
                "start_offset_mm": 2.0,
            }
        )
        with open(kit_path, "wb") as fh:
            pickle.dump(kit, fh)
        print("Normalized kit.pkl paper sizing (hc_over_spacing=0.62, hc_mm=4.96)", flush=True)

    calib_path = os.path.join(prof_dir, "calib.json")
    if os.path.exists(calib_path):
        with open(calib_path, encoding="utf-8") as fh:
            calib = json.load(fh)
        calib["pen_px"] = 3.2
        with open(calib_path, "w", encoding="utf-8") as fh:
            json.dump(calib, fh, indent=1)
        print("Updated calib.json pen_px=3.2", flush=True)


def pregenerate_cjk(name: str, variants: int, keep_p: float = 0.8, chunk: int = 500) -> None:
    import torch
    from p3.write import Profile

    neat_path = os.path.join(ROOT, "data/p3/preset_neat/gen.pkl")
    with open(neat_path, "rb") as fh:
        neat_gen = pickle.load(fh)
    all_cjk = sorted(neat_gen["cjk"].keys())
    prof = Profile(name, use_calib=True)
    already = len(prof.gen.get("own_cjk", {})) + len(prof.gen.get("cjk", {}))
    print(f"Target common CJK chars: {len(all_cjk)}, existing in profile: {already} (keep_p={keep_p}, chunk={chunk})", flush=True)

    t0 = time.time()
    for i in range(0, len(all_cjk), chunk):
        batch = all_cjk[i : i + chunk]
        missing = prof.ensure(batch, variants=variants, keep_p=keep_p)
        done = min(i + chunk, len(all_cjk))
        elapsed = (time.time() - t0) / 60.0
        extra = f" | skipped_no_content={len(missing)}" if missing else ""
        print(f"pregen: {done}/{len(all_cjk)} ({elapsed:.1f} min){extra}", flush=True)
        if getattr(torch, "mps", None) and torch.mps.is_available():
            torch.mps.empty_cache()


def print_quality_stats(name: str) -> None:
    gen_path = os.path.join(ROOT, "data/p3", name, "gen.pkl")
    with open(gen_path, "rb") as fh:
        gen = pickle.load(fh)
    cjk = gen.get("cjk", {})
    counts = [len(cjk[c][0]) for c in PROBE_CJK if c in cjk and cjk[c]]
    avg = (sum(counts) / len(counts)) if counts else 0.0
    print(f"QUALITY_CHECK: cjk_total={len(cjk)}, probe_hits={len(counts)}/{len(PROBE_CJK)}, avg_strokes_per_char={avg:.2f}", flush=True)


def package_profile(name: str, out_dir: str, archive_suffix: str = "") -> str:
    prof_dir = os.path.join(ROOT, "data/p3", name)
    keep_files = ["kit.pkl", "gen.pkl", "calib.json", "targets.json", "sheet_profile.json", "source.txt"]
    os.makedirs(out_dir, exist_ok=True)
    out_tar = os.path.join(out_dir, f"{name}_profile{archive_suffix}.tar.gz")
    with tarfile.open(out_tar, "w:gz") as tf:
        for fn in keep_files:
            fp = os.path.join(prof_dir, fn)
            if os.path.exists(fp):
                tf.add(fp, arcname=f"{name}/{fn}")
                print(f"  + {fn} ({os.path.getsize(fp) / 1e6:.2f} MB)", flush=True)

    ft = os.path.join(prof_dir, "sdt_ft.pt")
    if os.path.exists(ft):
        ft_dst = os.path.join(out_dir, f"{name}_sdt_ft.pt")
        shutil.copy2(ft, ft_dst)
        print(f"Backed up fine-tuned weights: {ft_dst} ({os.path.getsize(ft_dst) / 1e6:.1f} MB)", flush=True)

    print(f"PACK_DONE {out_tar} ({os.path.getsize(out_tar) / 1e6:.2f} MB)", flush=True)
    return out_tar


def main() -> None:
    ap = argparse.ArgumentParser(description="Resume and package Holograph profile on Colab.")
    ap.add_argument("--name", default="my_hand")
    ap.add_argument("--pdfs", default="/content/holograph_my_hand/homework_pdfs")
    ap.add_argument("--mode", default="quality", choices=["quality", "fast"])
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--pregen", type=int, default=6, help="Variants per CJK char to pre-generate (0 to skip)")
    ap.add_argument("--keep-p", type=float, default=0.85, help="Recognizer confidence threshold for pregen CJK")
    ap.add_argument("--chunk", type=int, default=500, help="Chunk size between atomic gen.pkl saves")
    ap.add_argument("--rebuild-cjk-base", action="store_true", help="Drop sdt_ft.pt & raster own_cjk, regenerate CJK cleanly from base SDT")
    ap.add_argument("--archive-suffix", default="", help="Optional suffix before .tar.gz (e.g. _v2)")
    ap.add_argument("--out-dir", default="/content")
    a = ap.parse_args()

    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

    if a.rebuild_cjk_base:
        prepare_clean_base_rebuild(a.name)
    else:
        run_stream(
            [
                sys.executable,
                "-u",
                "-m",
                "p3.auto",
                "prepare",
                "--pdfs",
                a.pdfs,
                "--name",
                a.name,
                "--mode",
                a.mode,
                "--procs",
                str(a.procs),
            ]
        )
        run_stream([sys.executable, "-u", "-m", "p3.calibrate", "--name", a.name])

    if a.pregen > 0:
        pregenerate_cjk(a.name, a.pregen, keep_p=a.keep_p, chunk=a.chunk)
    print_quality_stats(a.name)
    package_profile(a.name, a.out_dir, archive_suffix=a.archive_suffix)


if __name__ == "__main__":
    main()
