"""The irregularity knob: how untidy the page is, around the person's own calibrated level.

  m = 0    tidy: the same handwriting, written carefully (still a pen, still not typeset)
  m = 1    the person as measured on their own pages (p3.calibrate)
  m = 2    twice as far from tidy as the person (hurried)

Every irregularity parameter moves on the line between a tidy writer's value (TIDY_*) and the
person's calibrated value: v = tidy + m * (own - tidy); spreads stay >= 0. Text (sizes, baseline,
spacing, row tilt and start) and formulas (fraction parts off-centre, scripts, bars, roots,
matrix cells) have separate knobs. Habits that are not untidiness stay the person's at every m:
the spacing scale, script sizes and raises, fraction gaps, root shape.

What the knob does not change: the shapes of the characters themselves (the person's own
samples and the fine-tuned model's characters are used as they are).
"""
import copy

TIDY_IRREG = {"size_sd": 0.04, "base_sd": 0.01, "gap_sd": 0.10, "tilt_mean": 0.0, "tilt_sd": 0.2, "start_sd": 0.2}
TIDY_LOOSE = {"off_sd": 0.03, "gap_sd": 0.05, "bar_tilt_mean": 0.0, "bar_tilt_sd": 0.5, "bar_end_sd": 0.02,
              "glyph_pos_sd": 0.01, "glyph_size_sd": 0.02, "root_tilt": 0.0, "cell_dx_sd": 0.01, "cell_dy_sd": 0.008,
              "sup": {"scale_sd": 0.05, "raise_sd": 0.05, "gap_sd": 0.03},
              "sub": {"scale_sd": 0.05, "raise_sd": 0.05, "gap_sd": 0.03}}
M_MAX = 3.0
MESSY_PRESETS = {
    "exam": (0.4, 0.4),
    "normal": (1.0, 1.0),
    "rushed": (1.8, 1.6),
    "deadline": (2.5, 2.2),
}


def resolve_messy(val):
    """Resolve a messy float, numeric string, or preset name to a (text_m, math_m) tuple."""
    if isinstance(val, str):
        key = val.strip().lower()
        if key in MESSY_PRESETS:
            return MESSY_PRESETS[key]
        try:
            m = float(key)
        except ValueError as e:
            raise ValueError(
                f"unknown messy level {val!r}; expected a float or one of {', '.join(MESSY_PRESETS)}"
            ) from e
        return (m, m)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        m = float(val)
        return (m, m)
    if isinstance(val, (tuple, list)) and len(val) == 2:
        return (float(val[0]), float(val[1]))
    raise ValueError(f"invalid messy value: {val!r}")


def _mix(own, tidy, m):
    out = copy.deepcopy(own)
    for k, t in tidy.items():
        if k not in own:
            continue
        if isinstance(t, dict):
            out[k] = _mix(own[k], t, m)
        else:
            v = t + m * (own[k] - t)
            out[k] = max(v, 0.0) if k.endswith("_sd") else v
    return out


def apply(calib, text=1.0, math=1.0):
    """calib (p3.calibrate's calib.json) with its irregularity set to the knobs."""
    text = min(max(float(text), 0.0), M_MAX)
    math = min(max(float(math), 0.0), M_MAX)
    out = dict(calib)
    if calib.get("irreg"):
        out["irreg"] = _mix(calib["irreg"], TIDY_IRREG, text)
    if calib.get("loose"):
        out["loose"] = _mix(calib["loose"], TIDY_LOOSE, math)
    out["messy"] = {"text": text, "math": math}
    return out


def main():
    """Check the knob: measure generated pages at several levels with the calibration's detectors
    (-> runs/p5/<name>/messy.json) and write one document at each level for the eye."""
    import argparse
    import json
    import os
    import numpy as np
    from p3.calibrate import errors, measure
    from p3.write import Profile, write_doc
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--levels", type=float, nargs="+", default=[0, 0.5, 1, 1.5, 2])
    ap.add_argument("--md", default="p3/samples/wave.md")
    a = ap.parse_args()
    T = json.load(open(f"data/p3/{a.name}/targets.json"))
    res = {}
    for m in a.levels:
        prof = Profile(a.name, messy=(m, m))
        paper = "ruled_cream" if np.isfinite(prof.kit["paper"].get("spacing_mm", float("nan"))) else "blank"
        e = errors(T, measure(prof, paper, 300))
        res[str(m)] = {k: v["generated"] for k, v in e.items()}
        res["target"] = {k: v["target"] for k, v in e.items()}
        print(m, {k: v["generated"] for k, v in e.items()}, flush=True)
        out = f"runs/p5/{a.name}/messy/{os.path.basename(a.md)[:-3]}_m{m:g}"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        write_doc(prof, open(a.md).read(), "ruled_cream", 11, out, ["ipad"])
    json.dump(res, open(f"runs/p5/{a.name}/messy.json", "w"), indent=1)


if __name__ == "__main__":
    main()
