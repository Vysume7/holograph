#!/usr/bin/env python3
"""Resume / complete Holograph Colab personal profile pipeline cleanly with streaming logs.

Runs ``p3.auto prepare`` (reusing cached stages when ``--force`` is omitted),
``p3.calibrate``, optional full common-CJK pre-generation into ``gen.pkl``, and
packages ``<name>_profile.tar.gz`` (plus ``sdt_ft.pt`` if present) into ``--out-dir``.
"""
from __future__ import annotations

import argparse
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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


def pregenerate_cjk(name: str, variants: int) -> None:
    from p3.write import Profile

    neat_path = os.path.join(ROOT, "data/p3/preset_neat/gen.pkl")
    with open(neat_path, "rb") as fh:
        neat_gen = pickle.load(fh)
    all_cjk = sorted(neat_gen["cjk"].keys())
    prof = Profile(name, use_calib=True)
    already = len(prof.gen.get("own_cjk", {})) + len(prof.gen.get("cjk", {}))
    print(f"Target common CJK chars: {len(all_cjk)}, existing in profile: {already}", flush=True)

    chunk = 1000
    t0 = time.time()
    for i in range(0, len(all_cjk), chunk):
        batch = all_cjk[i : i + chunk]
        missing = prof.ensure(batch, variants=variants)
        done = min(i + chunk, len(all_cjk))
        elapsed = (time.time() - t0) / 60.0
        extra = f" | skipped_no_content={len(missing)}" if missing else ""
        print(f"pregen: {done}/{len(all_cjk)} ({elapsed:.1f} min){extra}", flush=True)


def package_profile(name: str, out_dir: str) -> str:
    prof_dir = os.path.join(ROOT, "data/p3", name)
    keep_files = ["kit.pkl", "gen.pkl", "calib.json", "targets.json", "sheet_profile.json", "source.txt"]
    os.makedirs(out_dir, exist_ok=True)
    out_tar = os.path.join(out_dir, f"{name}_profile.tar.gz")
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
    ap.add_argument("--out-dir", default="/content")
    a = ap.parse_args()

    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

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
        pregenerate_cjk(a.name, a.pregen)
    package_profile(a.name, a.out_dir)


if __name__ == "__main__":
    main()
