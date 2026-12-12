#!/usr/bin/env python3
"""Convert scanned ruled-paper handwriting images into clean Holograph profile PDFs.

Each page has its horizontal ruling lines erased (while preserving ink strokes that
cross over a rule), optional normalized [x0, y0, x1, y1] regions whited out, tiny
speckle noise removed, and light-grey vector ruling lines re-drawn on A4 so that
``p3.homework`` recovers exact row boundaries without tracing the lines as ink.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Iterable, Sequence

import cv2
import fitz
import numpy as np

A4_W_PT = 595.28
A4_H_PT = 841.89


def detect_ruling_lines(
    dark: np.ndarray,
    min_width_frac: float = 0.45,
    max_height_frac: float = 0.018,
) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """Detect page-wide horizontal ruling lines in a binary dark-pixel mask.

    Returns (line_mask_uint8, [(x0_px, x1_px, mean_y_px), ...]).
    """
    h, w = dark.shape
    v_dil = cv2.dilate(dark, np.ones((3, 1), np.uint8), iterations=1)
    h_kernel = np.ones((1, max(60, w // 12)), np.uint8)
    opened = cv2.morphologyEx(v_dil, cv2.MORPH_OPEN, h_kernel)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    min_w = min_width_frac * w
    max_h = max(16, int(max_height_frac * h))

    line_mask = np.zeros_like(dark)
    lines: list[tuple[float, float, float]] = []
    for idx in range(1, n_labels):
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if bw >= min_w and bh <= max_h:
            line_mask[labels == idx] = 255
            lines.append((float(x), float(x + bw), float(centroids[idx, 1])))
    return line_mask, lines


def cluster_lines(
    lines: Sequence[tuple[float, float, float]],
    y_tol_px: float,
) -> list[tuple[float, float, float]]:
    """Merge horizontal lines whose y-coordinates lie within ``y_tol_px``."""
    if not lines:
        return []
    ordered = sorted(lines, key=lambda item: item[2])
    clusters: list[list[tuple[float, float, float]]] = [[ordered[0]]]
    for item in ordered[1:]:
        if item[2] - clusters[-1][-1][2] <= y_tol_px:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    merged: list[tuple[float, float, float]] = []
    for group in clusters:
        x0 = min(g[0] for g in group)
        x1 = max(g[1] for g in group)
        ym = sum(g[2] for g in group) / len(group)
        merged.append((x0, x1, ym))
    return merged


def clean_scan_image(
    gray: np.ndarray,
    masks: Iterable[Sequence[float]] = (),
    dark_thresh: int = 185,
) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """Erase ruling lines cleanly, preserve crossing strokes, and apply masks."""
    h, w = gray.shape
    dark = (gray < dark_thresh).astype(np.uint8) * 255

    line_mask, raw_lines = detect_ruling_lines(dark)
    rm_band = cv2.dilate(line_mask, np.ones((5, 1), np.uint8), iterations=1)

    non_line_ink = (dark > 0) & (rm_band == 0)
    h_ink = cv2.dilate(non_line_ink.astype(np.uint8), np.ones((1, 3), np.uint8), iterations=1) > 0
    pad = np.pad(h_ink, ((6, 6), (0, 0)), mode="constant", constant_values=False)
    has_above = np.zeros_like(h_ink)
    has_below = np.zeros_like(h_ink)
    for dy in range(1, 7):
        has_above |= pad[6 - dy : 6 - dy + h, :]
        has_below |= pad[6 + dy : 6 + dy + h, :]
    keep_crossing = has_above & has_below

    cleaned = gray.copy()
    erase = (rm_band > 0) & (~keep_crossing)
    cleaned[erase] = 255

    for box in masks:
        if len(box) != 4:
            raise ValueError(f"Expected 4 normalized coordinates [x0, y0, x1, y1], got {box}")
        x0, y0, x1, y1 = box
        ix0 = max(0, min(w, int(round(x0 * w))))
        iy0 = max(0, min(h, int(round(y0 * h))))
        ix1 = max(0, min(w, int(round(x1 * w))))
        iy1 = max(0, min(h, int(round(y1 * h))))
        if ix1 > ix0 and iy1 > iy0:
            cleaned[iy0:iy1, ix0:ix1] = 255

    # Remove tiny isolated speckle noise (< 6 px).
    ink_cc = (cleaned < dark_thresh).astype(np.uint8)
    n_cc, cc_lab, cc_stats, _ = cv2.connectedComponentsWithStats(ink_cc, connectivity=8)
    small = np.zeros(n_cc, dtype=bool)
    small[1:] = cc_stats[1:, cv2.CC_STAT_AREA] < 6
    cleaned[small[cc_lab]] = 255

    # Whiten background and darken ink below raster_ink's 0.45 luminance cutoff.
    ink_px = cleaned < 190
    enhanced = np.full_like(cleaned, 255)
    enhanced[ink_px] = np.clip(cleaned[ink_px].astype(np.float32) * 0.55, 0, 110).astype(np.uint8)

    clustered = cluster_lines(raw_lines, y_tol_px=0.012 * h)
    return enhanced, clustered


def deskew_binary(
    ink: np.ndarray,
    norm: np.ndarray,
    max_deg: float = 4.0,
    step: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Rotate binary ink & normalized grayscale to maximize horizontal line-projection variance."""
    h, w = ink.shape
    center = (w / 2.0, h / 2.0)
    ink_u8 = ink.astype(np.uint8)
    best_angle = 0.0
    best_var = -1.0
    angles = np.arange(-max_deg, max_deg + step * 0.5, step)
    for ang in angles:
        mat = cv2.getRotationMatrix2D(center, float(ang), 1.0)
        rot = cv2.warpAffine(ink_u8, mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        row_sums = rot.sum(axis=1, dtype=np.float64)
        var = float(np.var(row_sums))
        if var > best_var:
            best_var = var
            best_angle = float(ang)

    if abs(best_angle) < 1e-6:
        return ink, norm, 0.0
    mat = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    rot_ink = cv2.warpAffine(ink_u8, mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    rot_norm = cv2.warpAffine(norm, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    return rot_ink, rot_norm, round(best_angle, 2)


def clean_photo_image(
    gray: np.ndarray,
    masks: Iterable[Sequence[float]] = (),
    dark_thresh: int = 165,
) -> tuple[np.ndarray, list[tuple[float, float, float]], float]:
    """Normalize uneven photo lighting, isolate bright paper, remove borders/artifacts, and deskew."""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (11, 11), 0)
    paper = (blur > 110).astype(np.uint8) * 255
    contours, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    paper_mask = np.zeros_like(paper)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(paper_mask, [largest], -1, 255, thickness=cv2.FILLED)
        paper_mask = cv2.erode(paper_mask, np.ones((19, 19), np.uint8), iterations=1)
    else:
        paper_mask[:] = 255

    bg = cv2.medianBlur(gray, 31).astype(np.float32)
    norm = np.clip(gray.astype(np.float32) / np.maximum(bg, 1.0) * 255.0, 0, 255).astype(np.uint8)

    ink = (norm < dark_thresh) & (paper_mask > 0)
    for box in masks:
        if len(box) != 4:
            raise ValueError(f"Expected 4 normalized coordinates [x0, y0, x1, y1], got {box}")
        x0, y0, x1, y1 = box
        ix0 = max(0, min(w, int(round(x0 * w))))
        iy0 = max(0, min(h, int(round(y0 * h))))
        ix1 = max(0, min(w, int(round(x1 * w))))
        iy1 = max(0, min(h, int(round(y1 * h))))
        if ix1 > ix0 and iy1 > iy0:
            ink[iy0:iy1, ix0:ix1] = False

    n_cc, cc_lab, cc_stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = np.zeros(n_cc, dtype=bool)
    max_bw = 0.35 * w
    max_bh = 0.25 * h
    max_area = 0.015 * h * w
    for idx in range(1, n_cc):
        area = int(cc_stats[idx, cv2.CC_STAT_AREA])
        bw = int(cc_stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(cc_stats[idx, cv2.CC_STAT_HEIGHT])
        if area >= 5 and bw <= max_bw and bh <= max_bh and area <= max_area:
            keep[idx] = True
    ink = keep[cc_lab]

    ink, norm, best_angle = deskew_binary(ink, norm)
    enhanced = np.full_like(norm, 255)
    enhanced[ink] = np.clip(norm[ink].astype(np.float32) * 0.5, 0, 95).astype(np.uint8)
    return enhanced, [], best_angle


def write_profile_pdf(
    cleaned_gray: np.ndarray,
    lines: Sequence[tuple[float, float, float]],
    out_pdf: str,
) -> dict:
    """Write a single-page A4 PDF containing the cleaned image and vector ruling lines."""
    h, w = cleaned_gray.shape
    ok, buf = cv2.imencode(".png", cleaned_gray)
    if not ok:
        raise RuntimeError(f"Failed to encode cleaned PNG for {out_pdf}")

    scale = min(A4_W_PT / w, A4_H_PT / h)
    dw = w * scale
    dh = h * scale
    ox = (A4_W_PT - dw) / 2.0
    oy = (A4_H_PT - dh) / 2.0
    rect = fitz.Rect(ox, oy, ox + dw, oy + dh)

    os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
    doc = fitz.open()
    pg = doc.new_page(width=A4_W_PT, height=A4_H_PT)
    pg.insert_image(rect, stream=buf.tobytes())
    for x0, x1, ym in lines:
        p0 = fitz.Point(ox + x0 * scale, oy + ym * scale)
        p1 = fitz.Point(ox + x1 * scale, oy + ym * scale)
        pg.draw_line(p0, p1, color=(0.82, 0.82, 0.82), width=0.5)
    doc.save(out_pdf, deflate=True)
    doc.close()
    return {"out_pdf": out_pdf, "size_px": [w, h], "rules": len(lines)}


def process_one(
    input_path: str,
    output_path: str,
    masks: Iterable[Sequence[float]] = (),
    mode: str = "scan",
) -> dict:
    """Process one scan or notebook photo image into a Holograph profile PDF."""
    gray = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Cannot read image: {input_path}")
    if mode == "photo":
        cleaned, lines, deskew_deg = clean_photo_image(gray, masks=masks)
    elif mode == "scan":
        cleaned, lines = clean_scan_image(gray, masks=masks)
        deskew_deg = None
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'scan' or 'photo'")
    info = write_profile_pdf(cleaned, lines, output_path)
    info["input"] = input_path
    info["mode"] = mode
    if deskew_deg is not None:
        info["deskew_deg"] = deskew_deg
    return info


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Convert scanned ruled-paper handwriting images or photos into clean Holograph profile PDFs."
    )
    ap.add_argument("--manifest", help="JSON list of {input, output, masks?: [[x0,y0,x1,y1], ...], mode?: 'scan'|'photo'}")
    ap.add_argument("--input", help="Single input image path")
    ap.add_argument("--output", help="Single output PDF path")
    ap.add_argument("--mode", default="scan", choices=["scan", "photo"], help="Cleaning pipeline mode")
    ap.add_argument(
        "--masks",
        default="[]",
        help="JSON list of normalized [x0, y0, x1, y1] whiteout rectangles for --input mode",
    )
    args = ap.parse_args()

    if args.manifest:
        with open(args.manifest, encoding="utf-8") as fh:
            jobs = json.load(fh)
        results = [
            process_one(j["input"], j["output"], j.get("masks", ()), mode=j.get("mode", args.mode))
            for j in jobs
        ]
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    if not args.input or not args.output:
        ap.error("Provide either --manifest or both --input and --output.")
    res = process_one(args.input, args.output, json.loads(args.masks), mode=args.mode)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
