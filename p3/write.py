"""P5: write a Markdown + LaTeX document in a person's hand, from their profile (p3.auto prepare).

  python -m p3.write --name me_auto --md doc.md --paper ruled_cream --look ipad photo scan \
                     --out runs/p5/me_auto/doc

Markdown understood (one block per line group):
  # / ## heading           written a little larger, level 1 underlined by hand
  paragraph text           wrapped to the page width; inline formulas $...$
  - item / 1. item         list items (hanging indent)
  $$ ... $$  or  \\[ ... \\] a displayed formula (may span lines in the source)
  | a | b |  table         first row = header; the |---| separator line is optional; cells may
                           hold $...$; grid lines drawn by hand
  blank line               paragraph break; "---" a little extra space
Lines wrap at the right margin (checked on the real ink, not estimated) and pages break at the
bottom; several pages come out as <out>_1.png, <out>_2.png ...

Looks (p3.look): ipad = the electronic page as an iPad notes app exports it; photo = the same
page as a phone photo of real paper; scan = as a flatbed scan.

Chinese characters the person never wrote are generated on demand by their fine-tuned SDT
(GPU) and cached in data/p3/<name>/gen.pkl.
"""
import argparse
import glob
import inspect
import json
import math
import os
import pickle
import random
import re

import numpy as np

from p3.auto import Paths, is_cjk

PAGE_BOTTOM = 0.93         # fraction of the page height below which nothing is written
RIGHT_MM = 8.0             # right margin on blank paper


# ------------------------------------------------------------------ markdown

# full-width marks people write the same as the ASCII ones (outside formulas)
FULL2HALF = {"（": "(", "）": ")", "；": ";", "！": "!", "？": "?", "％": "%", "＝": "=", "＋": "+", "－": "-",
             "：": "：", "“": "\"", "”": "\"", "‘": "'", "’": "'", "²": "^2", "　": " "}


def parse_md(text):
    """-> blocks: ("h", level, text) ("p", text) ("li", marker, text) ("math", latex)
    ("table", rows) ("gap", em)"""
    text = "".join(FULL2HALF.get(c, c) for c in text)
    lines = text.replace("\r\n", "\n").split("\n")
    blocks, para, i = [], [], 0

    def flush():
        if para:
            blocks.append(("p", " ".join(s.strip() for s in para)))
            para.clear()
    while i < len(lines):
        ln = lines[i].rstrip()
        s = ln.strip()
        if s.startswith("$$") or s.startswith("\\["):
            flush()
            close = "$$" if s.startswith("$$") else "\\]"
            body = s[2:]
            if body.rstrip().endswith(close) and len(body.strip()) >= len(close):
                body = body.rstrip()[:-len(close)]
            else:
                i += 1
                while i < len(lines) and close not in lines[i]:
                    body += " " + lines[i].strip()
                    i += 1
                if i < len(lines):
                    body += " " + lines[i].split(close)[0].strip()
            blocks.append(("math", body.strip()))
        elif s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in _split_row(lines[i].strip())]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            blocks.append(("table", rows))
            continue
        elif s.startswith("#"):
            flush()
            lev = len(s) - len(s.lstrip("#"))
            blocks.append(("h", lev, s[lev:].strip()))
        elif re.match(r"^([-*+]|\d+[.)、])\s+", s):
            flush()
            m = re.match(r"^([-*+]|\d+[.)、])\s+(.*)$", s)
            mark = m.group(1)
            blocks.append(("li", "·" if mark in "-*+" else mark, m.group(2)))
        elif s in ("---", "***"):
            flush()
            blocks.append(("gap", 0.8))
        elif not s:
            flush()
        else:
            para.append(s)
        i += 1
    flush()
    return blocks


def _split_row(s):
    """| a | $x|y$ | -> cells, not splitting inside $...$"""
    s = s.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    out, cur, math_ = [], "", False
    for ch in s:
        if ch == "$":
            math_ = not math_
        if ch == "|" and not math_:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def md_chars(blocks):
    s = set()
    for b in blocks:
        texts = [b[2]] if b[0] in ("h", "li") else [b[1]] if b[0] in ("p", "code") else \
            [c for r in b[1] for c in r] if b[0] == "table" else []
        for t in texts:
            s |= set(re.sub(r"\$[^$]*\$", "", t))
            s |= {c for f in re.findall(r"\$([^$]*)\$", t) for c in f if is_cjk(c)}   # \text{中文} in formulas
        if b[0] in ("math", "figure"):
            s |= {c for c in b[1] if is_cjk(c)}
        if b[0] == "image":                       # the caption, and the note written on real paper
            s |= set(b[2]) | set("见附图：")
    return s


RELS = ("=", "\\leq", "\\geq", "\\le", "\\ge", "<", ">", "\\approx", "\\neq", "\\Rightarrow", "\\equiv",
        "\\implies", "\\iff", "\\Leftrightarrow", "\\to", "\\rightarrow", "\\longrightarrow", "\\sim")
CE_ARROWS = ("->", "<=>", "<->", "<-", "<=>>", "<<=>", "=")


def split_ce(latex, keep_first):
    r"""\ce{2KMnO4 + 16HCl -> 2KCl + ...} too wide: cut before the arrows (and, when that is not
    enough, before the plus signs) into several \ce{...}; mhchem sets "\ce{-> 2KCl}" fine"""
    m = re.fullmatch(r"\s*\\ce\{(.*)\}\s*", latex, re.S)
    if not m:
        return None
    toks = m.group(1).split()
    arrows = [i for i, t in enumerate(toks) if t in CE_ARROWS and i > 0]
    cuts = arrows or [i for i, t in enumerate(toks) if t == "+" and i > 0]
    if not cuts:
        return None
    bounds = [0] + cuts + [len(toks)]
    return ["\\ce{" + " ".join(toks[a:b]) + "}" for a, b in zip(bounds, bounds[1:]) if b > a]


QUADS = {"\\qquad": 5, "\\quad": 3}                 # a quad -> about as many written spaces (~0.3 em each)
LOGIC = ("\\Longleftrightarrow", "\\Longrightarrow", "\\Leftrightarrow", "\\Rightarrow", "\\implies", "\\iff")


def split_sep(latex):
    r"""Where one displayed line holds several statements -- "a = b, \qquad c = d, \qquad i = 1, \dots, s"
    or "a = 0 \quad\Rightarrow\quad b = 0" -- people break between the statements, never inside one
    (P12: a cut only before "=" left "i" at the end of a line and "= 1, 2, ..., s" on the next).
    Cuts at top-level \qquad / \quad and before \Rightarrow, \iff ...; a quad becomes written spaces
    at the end of its piece. Returns [(piece, spaces)], or None when there is nothing to cut."""
    cuts, depth, i = [], 0, 0                    # (start, end, spaces): the piece before ends at start
    while i < len(latex):
        c = latex[i]
        if latex.startswith("\\begin{", i) or latex.startswith("\\left", i) and not latex[i + 5:i + 6].isalpha():
            depth += 1
        elif latex.startswith("\\end{", i) or latex.startswith("\\right", i) and not latex[i + 6:i + 7].isalpha():
            depth -= 1
        elif c in "{([":
            depth += 1
        elif c in "})]":
            depth -= 1
        elif c == "\\" and depth == 0:
            m = re.match(r"\\[A-Za-z]+", latex[i:])
            name = m.group(0) if m else ""
            if name in QUADS:
                cuts.append((i, i + len(name), QUADS[name]))
            elif name in LOGIC:
                cuts.append((i, i, 1))
            if name:
                i += len(name)
                continue
        i += 1
    # not right after an arrow: "\Rightarrow \quad b = 0" keeps the arrow with what follows it
    cuts = [(a, b, k) for a, b, k in cuts
            if not any(latex[:a].rstrip().endswith(arrow) for arrow in LOGIC)]
    out, start = [], 0
    for a, b, k in cuts:
        piece = latex[start:a].strip()
        if piece:
            out.append([piece, k])
        elif out:                                 # two separators in a row: the wider space
            out[-1][1] = max(out[-1][1], k)
        start = b
    piece = latex[start:].strip()
    if piece:
        out.append([piece, 0])
    return [tuple(p) for p in out] if len(out) > 1 else None


def split_rel(tok, keep_first=True, plus_only=False):
    """A $formula$ token too wide for a line, cut before each top-level relation (=, <, \\leq, ...)
    into tokens a line can break between, as people continue a long equation on the next line.
    keep_first: not before the first relation (people keep "y = ..." together and break before a
    later "="). plus_only: last resort for a formula still too wide after a relation cut -- ignore
    relations and \\left/\\right grouping, so a binary + or - becomes the break. Returns [tok] when
    there is nothing to cut."""
    a = tok.index("$")
    b = tok.index("$", a + 1)                   # the first formula; anything after it (。 $\square$) is its tail
    latex, tail = tok[a + 1:b], tok[b + 1:]
    if plus_only:
        latex = re.sub(r"\\(left|right)\.?", "", latex)
    else:
        ce = split_ce(latex, keep_first)
        if ce:
            out = [f"${q}$ " for q in ce]
            out[-1] = out[-1].rstrip() + tail
            return out
        seps = split_sep(latex)
        if seps:
            out = [f"${q}$" + " " * k for q, k in seps]
            out[-1] = out[-1].rstrip() + tail
            return out
    cuts, plus, depth, i = [], [], 0, 0
    while i < len(latex):
        c = latex[i]
        if c in "{(" or (c == "[" and not plus_only):   # P(|Z| < 2) stays whole, unless plus_only
            depth += 1
        elif c in "})" or (c == "]" and not plus_only):
            depth -= 1
        elif latex.startswith("\\begin{", i):     # never inside an environment (matrix, cases ...)
            depth += 1
        elif latex.startswith("\\end{", i):
            depth -= 1
        elif latex.startswith("\\left", i) and not latex[i + 5:i + 6].isalpha():
            depth += 1
        elif latex.startswith("\\right", i) and not latex[i + 6:i + 7].isalpha():
            depth -= 1
        elif depth == 0 and i > 0 and c in "+-" and latex[:i].rstrip()[-1:] not in "=<>({[,^_&+-" and \
                not latex[:i].rstrip().endswith(("\\le", "\\ge", "\\cdot", "\\times", "\\pm")):
            plus.append(i)                  # a binary + or -: a second choice of where to break
        elif depth == 0 and i > 0 and not plus_only:
            for r in RELS:
                if latex.startswith(r, i) and not (r[0] == "\\" and latex[i + len(r):i + len(r) + 1].isalpha()):
                    cuts.append(i)
                    break
        i += 1
    if plus_only:
        cuts = plus
    elif keep_first:
        cuts = cuts[1:]
    elif not cuts:
        cuts = plus                         # no relation to break at: before a + or - (people continue "+ ...")
    if not cuts:
        return [tok]
    parts = [latex[x:y].strip() for x, y in zip([0] + cuts, cuts + [len(latex)])]
    parts = [q for q in parts if q]
    out = [f"${q}$ " for q in parts]
    out[-1] = out[-1].rstrip() + tail
    return out


def _latin(ch):
    """accented Latin letters (Ampère) belong to their word"""
    import unicodedata
    return ch.isalpha() and "LATIN" in unicodedata.name(ch, "")


QED = ("$\\square$", "$\\blacksquare$", "$\\Box$", "$\\qed$", "□", "∎")


def tokens(text):
    """Breakable units: one Chinese character (with closing punctuation glued on), an ASCII
    word with its trailing space, or a whole $formula$."""
    out, i = [], 0
    while i < len(text):
        ch = text[i]
        if ch == "$":
            j = text.find("$", i + 1)
            j = len(text) - 1 if j < 0 else j
            out.append(text[i:j + 1])
            i = j + 1
        elif (ch.isascii() or _latin(ch)) and not ch.isspace():
            j = i
            while j < len(text) and (text[j].isascii() or _latin(text[j])) and not text[j].isspace() and text[j] != "$":
                j += 1
            out.append(text[i:j])
            i = j
        elif ch.isspace():
            if out:
                out[-1] += " "
            i += 1
        else:
            out.append(ch)
            i += 1
    glued = []
    for t in out:                                          # no line starts with closing punctuation
        if glued and t and t[0] in "，。、；：！？）》”’,.;:!?)" and not t.startswith("$"):
            glued[-1] += t
        elif glued and t.strip() in QED:
            glued[-1] += t                                 # nor with the end-of-proof square (P12: alone on a line)
        else:
            glued.append(t)
    return glued


def text_width(page, t, em):
    """Estimated written width of a piece of text with $formulas$ (wrapping checks the real ink)."""
    w = 0.0
    for i, part in enumerate(t.split("$")):
        if i % 2:
            try:
                x0, _, x1, _ = page.math_extent(part, em)
                w += x1 - x0 + 0.3 * em
            except Exception:
                w += 3 * em
        else:
            w += sum(1.2 * em if is_cjk(c) else 0.62 * em if c != " " else 0.32 * em for c in part)
    return w


# ------------------------------------------------------------------ the person

def clean_letter(c, strokes):
    """A harvested letter sometimes carries a neighbour's dot (a full stop, a dot written under it).
    Letters other than i and j have no dots: drop strokes under 15% of the glyph's height that do
    not touch the rest."""
    if c in "ij" or not (c.isascii() and c.isalpha()) or len(strokes) < 2:
        return strokes
    S = [np.asarray(q, float) for q in strokes]
    P = np.concatenate(S)
    H = max(np.ptp(P[:, 1]), 1e-6)
    keep = []
    for i, q in enumerate(S):
        small = max(np.ptp(q[:, 0]), np.ptp(q[:, 1])) < 0.15 * H
        if small:
            rest = np.concatenate([r for j, r in enumerate(S) if j != i])
            d = np.min(np.hypot(*(rest[None, :, :] - q[:, None, :]).transpose(2, 0, 1)))
            if d > 0.05 * H:
                continue
        keep.append(q)
    return keep or strokes


def own_digit_gap(name, st):
    """the person's gap between two digits of a number, in the units of style gap_digit (Chinese
    character heights): measured on every segmented row of their pages (p6.spacing). The kit's
    gap_digit is the gap after a digit to whatever follows (often Chinese or a space) and spread
    numbers out ("5 3 . 8 2")."""
    try:
        from p6.spacing import gaps_from_rows, real_rows
        dd = gaps_from_rows(real_rows(name))["dd"]
        if len(dd) >= 20 and np.isfinite(st.get("rel_h_digit", np.nan)):
            return float(np.median(dd)) * float(st["rel_h_digit"])
    except Exception as e:
        print("digit gap not measured:", e)
    return None


def steady_equals(samples, k=0.45, keep_min=12):
    """the person's "=" often joins its two bars with a hook; where one stroke climbs more than k of
    the sign's height, a narrow "=" reads as "<" (P6/P7: "|A| = 0", "y = x^2" in figure labels).
    Those samples are left out of the formula pool (the person's own, just not the most hooked)."""
    if not samples:
        return samples
    def climb(s):
        P = np.concatenate(s)
        H = max(np.ptp(P[:, 1]), 1e-6)
        return max(np.ptp(st[:, 1]) for st in s) / H
    keep = [s for s in samples if climb(s) <= k]
    if len(keep) < keep_min:
        keep = sorted(samples, key=climb)[:keep_min]
    return keep


class Profile:
    def __init__(self, name, use_calib=True, messy=None):
        """messy: (text, math) irregularity knobs, 1 = the person's own level (p3.messy)."""
        from p1.formula import hand_layout
        from p2.demo import load_mw
        hand_layout(0.7, 1.0, 1.0)
        self.P = Paths(name)
        self.name = name
        self.kit = pickle.load(open(self.P.kit, "rb"))
        self.gen = pickle.load(open(self.P.gen, "rb"))
        self.gen["own_warp"] = {c: [clean_letter(c, g) for g in v] for c, v in self.gen["own_warp"].items()}
        self.mw = load_mw()
        clean = "data/p7/mw_symbols_clean.pkl"           # samples read back as their symbol (p7.clean_pool)
        self.default = pickle.load(open(clean if os.path.exists(clean) else "data/p1/mw_symbols_all.pkl", "rb"))
        cp = os.path.join(self.P.d, "calib.json")
        self.calib = json.load(open(cp)) if (use_calib and os.path.exists(cp)) else {}
        self.tidy = self.kit.get("preset", {}).get("tidy", {})     # P10 neat presets
        if self.tidy.get("messy") is not None and self.calib:
            m = messy or (1.0, 1.0)
            messy = (m[0] * self.tidy["messy"], m[1] * self.tidy["messy"])
        if messy is not None and self.calib:
            from p3.messy import apply
            self.calib = apply(self.calib, *messy)
        st = dict(self.kit["style"])
        if "gap_dd" not in st:
            st["gap_dd"] = own_digit_gap(name, st)
        self.kit = dict(self.kit, style=st)

    # ---- glyphs on demand
    def ensure(self, chars, variants=12, keep_p=0.8, redo=False):
        """Chinese characters the person never wrote, from the fine-tuned model: of `variants`
        drafts keep those the recogniser reads at p >= keep_p (at least the best 2). The model's
        drafts are on average scrawlier than the person's own harvested characters, so only the
        clearer ones are kept (p5 log 5h)."""
        keep_p = max(keep_p, self.tidy.get("keep_p", 0.0))
        variants = max(variants, self.tidy.get("variants", 0))
        temp = float(self.tidy.get("temp", 0.45))
        need = sorted(c for c in chars if is_cjk(c) and c not in self.gen["own_cjk"] and (redo or not self.gen["cjk"].get(c)))
        if not need:
            return []
        try:                                        # only now: writing with a preset's library needs no torch
            import torch
            from bench.b1_cross import SDT
            from p2.generate import ZH_CONTENT, best_device, filter_variants, load_sdt, run
            if not os.path.exists(ZH_CONTENT):
                raise ImportError("no SDT content file")
        except Exception as e:
            borrowed = self.borrow(need)
            need = [c for c in need if c not in borrowed]
            if borrowed:
                print(f"{len(borrowed)} Chinese characters are not in this hand's library; without the GPU setup "
                      f"they are borrowed from another preset: {''.join(sorted(borrowed))}", flush=True)
            if need:
                print(f"{len(need)} Chinese characters are in no library here and generating them needs "
                      f"the GPU setup ({e}); they are left out: {''.join(need)}", flush=True)
            return need
        zh_content = pickle.load(open(ZH_CONTENT, "rb"))
        missing = [c for c in need if c not in zh_content]
        need = [c for c in need if c in zh_content]
        if need:
            dev = best_device()
            m = load_sdt("configs/CHINESE_CASIA.yml", os.path.join(SDT, "model_zoo/Chinese/checkpoint-iter199999.pth"))
            if os.path.exists(self.P.sdt):             # a person's fine-tuned model; presets use the base model
                m.load_state_dict(torch.load(self.P.sdt, map_location=dev, weights_only=False))
            out = {"x": {"cjk": {c: [] for c in need}, "en": {}}}
            for v in range(variants):
                for a in range(0, len(need), 64):
                    for c, s in run(m, self.kit["zh_style"], zh_content, need[a:a + 64], temp, 120, seed=v).items():
                        out["x"]["cjk"][c].append(s)
            if self.tidy.get("full_strokes"):
                from bench.b2_pot import load_recog
                from p10.neatest import choose
                rec, cls = load_recog("runs/b2/recog.pt", dev=dev)
                out["x"]["cjk"] = choose(
                    out["x"]["cjk"],
                    rec,
                    cls,
                    keep_p=keep_p,
                    keep=float(self.tidy.get("slant_keep", 0.80)),
                    max_keep=int(self.tidy.get("max_keep", 6)),
                    square=float(self.tidy.get("square", 0.15)),
                )
                del rec
            else:
                filter_variants(out, "runs/b2/recog.pt", keep_p=keep_p, min_keep=2, top1=True)
            self.gen["cjk"].update(out["x"]["cjk"])
            # atomic: other writers running in parallel may be reading this preset's gen.pkl
            tmp = f"{self.P.gen}.{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                pickle.dump(self.gen, f)
            os.replace(tmp, self.P.gen)
            del m
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f"generated {len(need)} Chinese characters" + (f"; no model content for {''.join(missing)}" if missing else ""),
              flush=True)
        return missing

    def borrow(self, chars):
        """characters this hand lacks, from the other preset hands installed here (the neatest first): a
        borrowed character is a little off in style, a missing one is a hole in the page. In memory only."""
        got = {}
        order = sorted(glob.glob("data/p3/preset_*/gen.pkl"), key=lambda f: ("neat" not in f, f))
        for f in order:
            if f.startswith(f"data/p3/{self.name}/") or not chars:
                continue
            try:
                lib = pickle.load(open(f, "rb"))["cjk"]
            except Exception:
                continue
            for c in [c for c in chars if lib.get(c)]:
                got[c] = lib[c]
            chars = [c for c in chars if c not in got]
        self.gen["cjk"].update(got)
        return set(got)

    def page(self, seed, paper):
        from p1.formula import Writer
        from p1.page import Pen
        from p2.demo import new_page
        from p2.pools import user_pool
        g = self.gen
        page = new_page(self.kit, g, self.mw, "p2", seed)
        page.pen = Pen(self.calib.get("pen_px", 4.0) * getattr(self, "pen_scale", 1.0), seed,
                       kind=getattr(self, "pen_kind", "gel"))
        page.math = Writer(user_pool(self.default, g["own_warp"], self.kit["kit_digits"], g["en"], ops=g.get("ops_latex"),
                                     words=g.get("words")), seed=seed, slant=0.0, synth_root=True)
        pp = self.kit["paper"]
        paper = paper or "blank"
        if paper == "blank":                       # invisible rulings at the person's own row pitch
            from p1.page import PAPERS
            hc = pp.get("hc_mm", float("nan"))
            hc = hc if np.isfinite(hc) else 4.6
            sp = pp.get("spacing_mm", float("nan"))
            sp = sp if np.isfinite(sp) else hc / pp["hc_over_spacing"]
            PAPERS["blank"] = {"color": (252, 252, 250), "rule_color": (0, 0, 0), "rule_w": 0, "invisible": True,
                               "spacing_mm": sp, "first_mm": 16.0, "columns_mm": [(12.0, 200.0)]}
        page.set_paper(paper, hc_over_spacing=pp["hc_over_spacing"], bottom_above_rule=pp["bottom_above_rule"],
                       start_offset_mm=pp["start_offset_mm"])
        if page.paper.get("grid"):
            # on squared paper people write at their own size and row pitch, not one row per k squares:
            # rows at the person's spacing, the grid is only background
            from p1.page import DPI, paper_rules
            mm = DPI / 25.4
            own = pp.get("spacing_mm", float("nan"))
            own = own if np.isfinite(own) else pp.get("hc_mm", 4.6) / pp["hc_over_spacing"]
            sp = own * mm
            r = paper_rules(page.paper)
            page.rules = list(np.arange(r[0], r[-1] + 0.5, sp))
            from p2.page import HC
            page.em = pp["hc_over_spacing"] * sp / HC
            page.bottom_above = pp["bottom_above_rule"] * sp
            page.y = page.rules[0] + 0.2 * sp
        if self.calib.get("irreg"):
            page.irreg = self.calib["irreg"]
        if self.calib.get("loose"):
            page.math.loose = self.calib["loose"]
        page.inline_frac = self.calib.get("inline_frac", "display")
        page.cjk_even = self.tidy.get("cjk_even", 0.0)
        page.label_scale = page.math.label_scale = dict(g.get("label_scale", {}))
        page.math.pool["="] = steady_equals(page.math.pool.get("="))
        src = getattr(page, "src", None)
        if src is not None and getattr(src, "ops_pool", None) and src.ops_pool.get("="):
            src.ops_pool = dict(src.ops_pool, **{"=": steady_equals(src.ops_pool["="])})

        def fallback(ch, page=page):                  # Chinese inside a formula: the page's own characters
            if not is_cjk(ch):
                return None
            try:
                return page.src.sample(ch)[0]
            except KeyError:
                return None
        page.math.fallback = fallback
        return page


# ------------------------------------------------------------------ layout

class Doc:
    """Pages of one document; lines are written, checked against the margins on the real ink,
    and undone (pen buffer restored) when they overflow."""

    def __init__(self, prof, paper, seed):
        from p1.page import DPI, H, W
        self.prof, self.paper, self.seed = prof, paper, seed
        self.figure_style = "freehand"            # or "ruler": straight lines stay straight (P8)
        self.figure_wobble = 1.0
        self.strike_rate = 0.0
        self.strike_style = "auto"
        self.W, self.H, self.mm = W, H, DPI / 25.4
        self.pages = []
        self.new_page()

    def new_page(self):
        p = self.prof.page(self.seed + 101 * len(self.pages), self.paper)
        p.right = self._right(p)
        p.bottom = PAGE_BOTTOM * self.H
        if p.paper.get("bottom_mm"):
            p.bottom = min(p.bottom, p.paper["bottom_mm"] * self.mm - 2 * self.mm)
        p.images = []
        p.strike_rate = getattr(self, "strike_rate", 0.0)
        p.strike_style = getattr(self, "strike_style", "auto")
        # a template with two ruled columns (the person's own iPad paper) is written column by
        # column, as people do: left column to the bottom, then the right one, then the next page
        cols = p.paper.get("columns_mm", [])
        p.cols = [(a * self.mm, b * self.mm - 1.5 * self.mm) for a, b in cols] if len(cols) > 1 and not p.paper.get("grid") else None
        if p.cols:
            p.col, p.x_off, p.y_top = 0, p.x0 - p.cols[0][0], p.y
            p.right = min(p.cols[0][1], p.right)
        self.pages.append(p)
        self.cur = p

    def next_area(self):
        """The next column of this page, or a new page."""
        p = self.cur
        if getattr(p, "cols", None) and p.col + 1 < len(p.cols):
            p.col += 1
            p.x0 = p.cols[p.col][0] + p.x_off + p.rng.uniform(-0.5, 0.5) * self.mm
            p.right = p.cols[p.col][1]
            p.y = p.y_top
            return
        self.new_page()

    def _right(self, p):
        return min(p.paper["columns_mm"][-1][1] * self.mm - 1.5 * self.mm, self.W - RIGHT_MM * self.mm)

    def snap(self):
        p = self.cur
        return (p.pen.ink.copy(), len(p.glyphs), len(p.boxes), p.y, p.line_id, getattr(p, "col", None), p.x0, p.right,
                len(p.pen.log), len(getattr(p, "images", [])), getattr(p, "deep", None))

    def undo(self, s):
        p = self.cur
        p.pen.ink[:] = s[0]
        del p.pen.log[s[8]:]
        if hasattr(p, "images"):
            del p.images[s[9]:]
        del p.glyphs[s[1]:]
        del p.boxes[s[2]:]
        p.y, p.line_id, p.deep = s[3], s[4], s[10]
        if s[5] is not None:
            p.col, p.x0, p.right = s[5], s[6], s[7]

    def ink_right(self, n0):
        xs = [q[:, 0].max() for g in self.cur.glyphs[n0:] for q in g["strokes"]]
        return max(xs) if xs else 0.0

    def ink_bottom(self, n0):
        ys = [q[:, 1].max() for g in self.cur.glyphs[n0:] for q in g["strokes"]]
        return max(ys) if ys else 0.0

    def write_line(self, text, indent):
        """Write as many tokens as fit on one line (grow from a width estimate until the real ink
        crosses the right margin, then take one back); returns the tokens left over."""
        toks = tokens(text)
        n = max(1, min(len(toks), self._guess(toks, indent)))
        shrinking = False
        while True:
            s = self.snap()
            g0 = len(self.cur.glyphs)
            self.cur.line("".join(toks[:n]).rstrip(), indent)
            over_r = self.ink_right(g0) > self.cur.right
            if self.ink_bottom(g0) > self.cur.bottom and g0 > 0:
                self.undo(s)
                self.next_area()
                continue
            if over_r and n == 1 and toks[0].startswith("$"):
                parts = split_rel(toks[0])          # one formula wider than the line: break it at = / <
                if len(parts) == 1:
                    parts = split_rel(toks[0], False)
                if len(parts) == 1:
                    parts = split_rel(toks[0], False, plus_only=True)   # then at a binary + or -
                if len(parts) > 1:
                    self.undo(s)
                    toks = parts + toks[1:]
                    continue
            if over_r and n > 1 and toks[n - 1].startswith("$"):
                parts = split_rel(toks[n - 1])      # the formula that crosses the margin: keep its head here
                if len(parts) == 1:
                    parts = split_rel(toks[n - 1], False, plus_only=True)
                if len(parts) > 1:
                    self.undo(s)
                    toks = toks[:n - 1] + parts + toks[n:]
                    continue
            if over_r and n > 1:
                self.undo(s)
                n -= 1
                shrinking = True
                continue
            if not over_r and not shrinking and n < len(toks):
                self.undo(s)
                n += 1
                continue
            return toks[n:]

    def _guess(self, toks, indent):
        p = self.cur
        em = p.em
        avail = p.right - (p.x0 + indent * em)
        w, k = 0.0, 0
        for t in toks:
            tw = text_width(p, t, em)
            if w + tw > 0.97 * avail:
                break
            w += tw
            k += 1
        return max(k, 1)

    def paragraph(self, text, indent=0.0, first_indent=None):
        rest, first = tokens(text), True
        plain = re.sub(r"\$[^$]*\$", "", text)
        letters = [c for c in plain if c.isalpha()]
        self.cur.latin_par = bool(letters) and sum(c.isascii() for c in letters) > 0.6 * len(letters)
        while rest:
            ind = first_indent if (first and first_indent is not None) else indent
            self.cur.continuing = not first          # continuation lines start nearly at the same place
            rest = self.write_line("".join(rest), ind)
            first = False
        self.cur.continuing = False
        self.cur.latin_par = False

    def gap(self, k):
        p = self.cur
        p.y += k * p.em

    def heading(self, level, text):
        p = self.cur
        if p.glyphs:
            self.gap(0.4)
        g0 = len(p.glyphs)
        self.paragraph(text, 0.0)
        if level == 1:
            p = self.cur
            P = np.concatenate([q for g in p.glyphs[g0:] for q in g["strokes"]]) if len(p.glyphs) > g0 else None
            if P is not None:
                y = P[:, 1].max() + 0.18 * p.em
                p.rule((P[:, 0].min() - 0.1 * p.em, y), (P[:, 0].max() + 0.2 * p.em, y + p.rng.uniform(-0.05, 0.05) * p.em))

    def item(self, mark, text, lvl=0):
        d = 1.4 * lvl                                # nested lists further in
        self.cur.list_item = True                    # item marks line up (p2.page ruled_line)
        try:
            if mark == "·":                          # a bullet: a short hand-drawn dash
                self.paragraph(f"- {text}", indent=1.0 + d, first_indent=0.2 + d)
            else:
                self.paragraph(f"{mark} {text}", indent=1.4 + d, first_indent=0.4 + d)
        finally:
            self.cur.list_item = False

    def display(self, latex):
        """A displayed formula; a multi-line one (align, gather ...) row by row, the rows of an
        align lined up roughly at their first relation, as a hand continues "= ..." under it."""
        from p2.page import display_fracs
        from p6.doc import display_rows
        rows = display_rows(latex)
        p = self.cur
        lw = []
        for left, right in rows:
            w = 0.0
            if left:
                try:
                    x0, _, x1, _ = p.math_extent(display_fracs(left), p.em)
                    w = (x1 - x0) / p.em + 0.3
                except Exception:
                    w = 0.0
            lw.append(w)
        wmax = max(lw) if any(left is not None for left, _ in rows) else 0.0
        for (left, right), w in zip(rows, lw):
            body = f"{left} {right}" if left else right
            ind = 2.0 + (wmax - w if left is not None else 0.0)
            rest = self.write_line(f"${display_fracs(body)}$", ind)
            while rest:                             # a long displayed equation continues further in
                ind = 3.0 + (wmax if left is not None else 0.0)
                rest = self.write_line("".join(rest), ind)

    def header(self, text):
        """name, student number, course ... on the first page's top line, to the right; on a form
        (answer sheet, lab report: paper "fields") each word into its printed field"""
        p = self.cur
        if p.paper.get("fields"):
            words = text.split()
            for (x, y), t in zip(p.paper["fields"], words):
                p.write(t, (x + p.rng.uniform(0, 3)) * self.mm, (y - p.rng.uniform(0.2, 0.6)) * self.mm, p.em * 0.72,
                        drift=False)
            if len(words) > len(p.paper["fields"]):
                rest = " ".join(words[len(p.paper["fields"]):])
                self.cur.line(rest, 0.0)
            return
        s = self.snap()
        g0 = len(p.glyphs)
        p.line(text, 0.0)                            # write it once to measure, then again at the right
        P = np.concatenate([q for g in p.glyphs[g0:] for q in g["strokes"]]) if len(p.glyphs) > g0 else None
        w = float(np.ptp(P[:, 0])) if P is not None else text_width(p, text, p.em)
        self.undo(s)
        self.cur.line(text, max(0.0, (self.cur.right - self.cur.x0 - w) / self.cur.em - 1.5))
        self.gap(0.3)

    def number_pages(self):
        """a page number at the bottom of every page, in the person's digits"""
        n = len(self.pages)
        for k, p in enumerate(self.pages):
            t = f"{k + 1}" if n < 2 or getattr(self, "lang", "zh") == "en" else f"{k + 1}/{n}"
            x = (p.x0 + p.right) / 2 - 0.3 * p.em * len(t) + p.rng.uniform(-0.3, 0.3) * p.em
            p.write(t, x, self.H * 0.965, p.em * 0.9, drift=False)

    def figure(self, tex):
        """a tikz / pgfplots / circuitikz / chemfig figure drawn by hand (p8.figure), centred a little
        left of the middle, its labels in the person's hand; moved to the next column or page whole"""
        from p8 import figure as F
        fig = F.layout(tex)
        if "error" in fig:
            print("figure not drawn:", fig["error"][:120], flush=True)
            return
        p = self.cur
        em = p.math_scale(p.em)
        avail = p.right - p.x0 - 1.0 * p.em
        draw_kw = {}
        if "wobble" in inspect.signature(F.draw).parameters:
            draw_kw["wobble"] = getattr(self, "figure_wobble", 1.0)
        st, w, h, miss = F.draw(fig, p.math, em, np.random.default_rng(self.seed * 1009 + len(p.glyphs)),
                                self.figure_style, max_w=avail, max_h=0.42 * self.H, **draw_kw)
        if miss:
            print("figure labels without handwriting:", miss, flush=True)
        if p.y + h + 0.8 * p.em > p.bottom and p.glyphs:
            self.next_area()
            p = self.cur
            avail = p.right - p.x0 - 1.0 * p.em
        x = p.x0 + 0.5 * p.em + max(0.0, (avail - w) * 0.4)
        y = p.y + 0.5 * p.em
        out = [q + (x, y) for q in st]
        dark = p.rng.uniform(0.88, 1.0)
        for q in out:
            p.pen.stroke(q, dark=dark)
        p.glyphs.append({"ch": "[figure]", "kind": "figure", "origin": "figure", "strokes": out, "line": p.line_id,
                         "src": None})
        p.y = y + h + 0.5 * p.em
        rules = getattr(p, "rules", None)
        if rules:
            nxt = [r for r in rules if r >= p.y]
            p.y = nxt[0] if nxt else p.y

    def image(self, src, caption):
        """a picture (photo, plot from a program) is pasted as it is, scaled to the column, with
        its caption written under it; when the file is not there, a note "see the attached figure"
        as before (P8)"""
        cap = caption.strip()
        zh = bool(re.search(r"[\u4e00-\u9fff]", cap)) or (getattr(self, "lang", "zh") == "zh" and not cap)
        path = src if os.path.isabs(src) else os.path.join(getattr(self, "base_dir", "."), src)
        if getattr(self, "on_paper", False):              # real paper has no printout on it
            path = None
        try:
            from PIL import Image
            iw, ih = Image.open(path).size
        except Exception:
            if src and path:
                print("picture not found:", src, flush=True)
            self.paragraph((f"(见附图：{cap})" if cap else "(见附图)") if zh else
                           (f"(see attached: {cap})" if cap else "(see attached figure)"), indent=1.0)
            return
        p = self.cur
        avail = p.right - p.x0 - 1.0 * p.em
        s = min(0.8 * avail / iw, 0.32 * self.H / ih)
        w, h = iw * s, ih * s
        if p.y + h + 2.5 * p.em > p.bottom and p.glyphs:
            self.next_area()
            p = self.cur
            avail = p.right - p.x0 - 1.0 * p.em
        x = p.x0 + 0.5 * p.em + max(0.0, (avail - w) * 0.5)
        y = p.y + 0.4 * p.em
        p.images.append((path, (x, y, x + w, y + h)))
        p.y = y + h + 0.2 * p.em
        rules = getattr(p, "rules", None)
        if rules:
            nxt = [r for r in rules if r >= p.y]
            p.y = nxt[0] if nxt else p.y
        if cap:
            self.paragraph((f"图：{cap}" if zh else f"Figure: {cap}"), indent=max(1.0, (avail - w) * 0.5 / p.em + 1.5))

    def code(self, text):
        """code or pseudocode: one written line per source line, its indentation kept"""
        for ln in text.rstrip("\n").split("\n"):
            if not ln.strip():
                self.gap(0.5)
                continue
            lead = len(ln) - len(ln.lstrip(" ")) + 4 * (len(ln) - len(ln.lstrip("\t")))
            self.paragraph(ln.strip(), indent=1.0 + 0.5 * lead + 1.0, first_indent=1.0 + 0.5 * lead)

    # ---- tables
    def table(self, rows):
        p = self.cur
        em = p.em
        ncol = max(len(r) for r in rows)
        rows = [r + [""] * (ncol - len(r)) for r in rows]
        cem = em * 0.92

        def cell_w(c):
            """the cell's real written width: write it off to the side, measure the ink, undo"""
            if not c:
                return 0.0
            s = self.snap()
            g0 = len(p.glyphs)
            p.write(c, 0.0, p.y + 2 * em, cem, drift=False)
            P = [q[:, 0] for g in p.glyphs[g0:] for q in g["strokes"]]
            self.undo(s)
            return float(np.ptp(np.concatenate(P))) if P else 0.0

        def cell_h(c):
            top, bot = -0.95 * cem, 0.25 * cem
            for seg in re.findall(r"\$([^$]*)\$", c):
                try:
                    x0, t, x1, b = p.math_extent(seg, cem)
                    off = p.math_base(0.0, cem)
                    top, bot = min(top, t + off), max(bot, b + off)
                except Exception:
                    pass
            return top, bot
        cw_all = [[cell_w(c) for c in r] for r in rows]
        widths = [max(cw_all[i][j] for i in range(len(rows))) * 1.08 + 1.1 * cem for j in range(ncol)]
        avail = p.right - p.x0 - 0.5 * em
        if sum(widths) > avail:
            # too wide (a narrow column of a two-column page): people write a wide table smaller
            # rather than cramming the cells; down to 70% of the text size, then the columns give
            cem *= max(0.7, avail / sum(widths))
            cw_all = [[cell_w(c) for c in r] for r in rows]
            widths = [max(cw_all[i][j] for i in range(len(rows))) * 1.08 + 1.1 * cem for j in range(ncol)]
        if sum(widths) > avail:
            k = avail / sum(widths)
            widths = [w * k for w in widths]
        ext = [[cell_h(c) for c in r] for r in rows]
        heights = [max(1.55 * cem, max(b - t for t, b in e) + 0.75 * cem) for e in ext]
        total = sum(heights)
        if p.y + total + 0.6 * em > p.bottom and p.glyphs:
            self.next_area()
            p = self.cur
        x0 = p.x0 + 0.3 * em + p.rng.uniform(-0.2, 0.2) * em
        y0 = p.y + 0.35 * em
        rules = getattr(p, "rules", None)
        if rules:                                   # start the table on a ruling, like people do
            nxt = [r for r in rules if r >= y0]
            if nxt:
                y0 = nxt[0]
        xs = [x0]
        for w in widths:
            xs.append(xs[-1] + w)
        ys = [y0]
        for h in heights:
            ys.append(ys[-1] + h)
        # the cells: centred horizontally, ink centred vertically
        for i, r in enumerate(rows):
            for j, c in enumerate(r):
                if not c:
                    continue
                t, b = ext[i][j]
                base = (ys[i] + ys[i + 1]) / 2 - (t + b) / 2
                cw = cw_all[i][j]
                x = (xs[j] + xs[j + 1]) / 2 - cw / 2 + p.rng.uniform(-0.1, 0.1) * cem
                p.write(c, x, base, cem, drift=False)
        # the grid, by hand: horizontal rules first (people draw rows, then columns)
        jit = lambda: p.rng.uniform(-0.12, 0.12) * em
        for y in ys:
            p.rule((xs[0] + jit(), y + jit() * 0.3), (xs[-1] + jit(), y + jit() * 0.3))
        for x in xs:
            p.rule((x + jit() * 0.3, ys[0] + jit()), (x + jit() * 0.3, ys[-1] + jit()))
        p.y = ys[-1] + 0.5 * em
        if rules:
            nxt = [r for r in rules if r >= p.y]
            p.y = nxt[0] if nxt else p.y

    def build(self, blocks, max_pages=None):
        """Write the blocks in order. max_pages: stop before the first block that would start page
        max_pages + 1 (a paragraph keeps the lines that fit, as running text goes on to the bottom;
        formulas and tables only whole; no heading left alone at the bottom), so a document
        longer than that ends on a full last page instead of a page with two lines."""
        hist = []
        for b in blocks:
            n_pages, s = len(self.pages), self.snap()
            self._block(b)
            if max_pages and len(self.pages) > max_pages:
                if b[0] in ("p", "li") and n_pages == max_pages:
                    del self.pages[max_pages:]       # running text simply goes on to the page's bottom
                    self.cur = self.pages[-1]
                    return
                del self.pages[n_pages:]
                self.cur = self.pages[-1]
                self.undo(s)
                while hist and hist[-1][0][0] in ("h", "gap") and hist[-1][1] == len(self.pages):
                    self.undo(hist.pop()[2])
                return
            hist.append((b, n_pages, s))

    def _block(self, b):
        if True:
            if b[0] == "h":
                self.heading(b[1], b[2])
            elif b[0] == "p":
                self.paragraph(b[1])
            elif b[0] == "li":
                self.item(b[1], b[2], b[3] if len(b) > 3 else 0)
            elif b[0] == "code":
                self.code(b[1])
            elif b[0] == "figure":
                self.figure(b[1])
            elif b[0] == "image":
                self.image(b[1], b[2])
            elif b[0] == "math":
                self.display(b[1])
            elif b[0] == "table":
                self.table(b[1])
            elif b[0] == "gap":
                self.gap(b[1])


def _pieces(latex, depth=0):
    """every piece a long formula may be broken into at the margin (split_rel, both ways, again on
    the pieces), so TeX sets them all in the document's one run instead of one run per piece"""
    out = []
    for kf in (True, False):
        parts = split_rel(f"${latex}$", kf)
        if len(parts) > 1:
            for q in parts:
                q = q.strip().strip("$")
                out.append(q)
                if depth < 3:
                    out += _pieces(q, depth + 1)
    return out


def doc_formulas(blocks):
    """every formula a document will write, in the forms the writer asks TeX for"""
    from p2.page import display_fracs
    from p6.doc import display_rows
    out = set()
    for b in blocks:
        texts = [b[2]] if b[0] in ("h", "li") else [b[1]] if b[0] == "p" else \
            [c for r in b[1] for c in r] if b[0] == "table" else []
        for t in texts:
            for f in re.findall(r"\$([^$]+)\$", t):
                out |= {f, display_fracs(f)}
                out |= set(_pieces(f)) | set(_pieces(display_fracs(f)))
        if b[0] == "math":
            for left, right in display_rows(b[1]):
                body = f"{left} {right}" if left else right
                out |= {display_fracs(body)} | set(_pieces(display_fracs(body)))
                if left:
                    out.add(display_fracs(left))
    out |= {display_fracs(f) for f in out}         # what the page actually asks for (hand_tex)
    return sorted(out)


def write_doc(prof, md_text, paper, seed, out, looks=("ipad",), max_pages=None, fmt="markdown", engine="tex",
              figure_style="freehand", header=None, page_numbers=False, strike_rate=0.0, pen="gel", pen_scale=1.0,
              ink=None, scene=None, scan_mode="color", base_dir=".", strike_style="auto", figure_wobble=1.0):
    """engine "tex": the document is read by pandoc (p6.doc; fmt "markdown" or "latex") and its
    formulas are laid out by XeLaTeX (p6.texmath); "mathtext": the P5 reader and layout."""
    from PIL import ImageFilter, Image
    import p1.formula
    from p3.look import make
    p1.formula.ENGINE = engine
    if engine == "tex":
        from p6 import texmath
        from p6.doc import parse
        blocks, pre, warn = parse(md_text, fmt)
        for w in warn:
            print("warning:", w)
        texmath.set_preamble(pre)
        texmath.prefetch(doc_formulas(blocks))
        bad = [f for f in doc_formulas(blocks) if "error" in texmath.default().entry(f)]
        for f in bad:
            print("TeX error:", f, "->", texmath.default().entry(f)["error"][:120])
    else:
        blocks = parse_md(md_text)
    missing = prof.ensure(md_chars(blocks) | set(header or ""))
    if missing:                         # characters no model can write: say so
        print("cannot write:", "".join(missing))
    prof.pen_kind, prof.pen_scale = pen, pen_scale
    txt = "".join(b[2] if b[0] in ("h", "li") else b[1] if b[0] == "p" else "" for b in blocks)
    letters = [c for c in txt if c.isalpha()]
    lang = "zh" if sum(is_cjk(c) for c in letters) > 0.2 * max(len(letters), 1) else "en"

    def make(on_paper):
        doc = Doc(prof, paper, seed)
        doc.base_dir = base_dir
        doc.figure_style = figure_style
        doc.figure_wobble = figure_wobble
        doc.on_paper = on_paper              # real paper: no pasted pictures, a note instead
        doc.lang = lang
        for p in doc.pages:
            p.strike_rate = strike_rate
            p.strike_style = strike_style
        doc.strike_rate = strike_rate
        doc.strike_style = strike_style
        if header:
            doc.header(header)
        doc.build(blocks, max_pages)
        if page_numbers:
            doc.number_pages()
        return doc

    from p1.page import PAPERS
    screen = [l for l in looks if l in ("ipad", "pdf")]
    physical = [l for l in looks if l not in ("ipad", "pdf")]
    if physical and PAPERS.get(paper or "", {}).get("screen_only"):
        print(f"warning: {paper} exists only on a screen (no real paper is dark); no {' '.join(physical)}")
        physical = []
    files, doc = [], None
    has_pics = any(b[0] == "image" for b in blocks)
    if screen:
        doc = make(False)
        files += render(doc, out, screen, seed, pen=pen, ink=ink, scene=scene, scan_mode=scan_mode)
    if physical:
        pdoc = make(True) if (has_pics or doc is None) else doc
        files += render(pdoc, out, physical, seed, pen=pen, ink=ink, scene=scene, scan_mode=scan_mode)
        doc = doc or pdoc
    return files, doc


def render(doc, out, looks, seed, pen="gel", ink=None, scene=None, scan_mode="color"):
    """the written pages in the asked looks (P9): ipad (PNG), pdf (vector, all pages in one file),
    photo, scan, scanapp (JPEG). ink: a name of p9.photo.INKS or None (the paper's own: light ink
    on dark paper, else black on the iPad and gel ink on real paper)."""
    from PIL import ImageFilter, Image
    from p9 import photo as PH
    files = []
    alphas = [np.asarray(Image.fromarray(p.pen.alpha()).filter(ImageFilter.GaussianBlur(0.4))) for p in doc.pages]
    for k, p in enumerate(doc.pages):
        spec = p.paper if not p.paper.get("invisible") else dict(p.paper, invisible=True)
        pics = getattr(p, "images", [])
        back = alphas[k + 1] if k + 1 < len(alphas) else None
        for look in looks:
            if look == "pdf":
                continue
            s = seed + 31 * k
            if look == "ipad":
                im = PH.ipad(alphas[k], spec, s, ink=PH.ink_rgb(ink, spec, pen, default=(18, 18, 20)), kind=pen, pics=pics)
            elif look == "photo":
                im = PH.photo(alphas[k], spec, s, ink=ink, kind=pen, scene=scene, back=back, pics=pics)
            elif look == "scan":
                im = PH.scan(alphas[k], spec, s, ink=ink, kind=pen, back=back, pics=pics)
            else:
                im = PH.scanapp(alphas[k], spec, s, ink=ink, kind=pen, mode=scan_mode, back=back, scene=scene, pics=pics)
            f = f"{out}_{k + 1}_{look}." + ("png" if look == "ipad" else "jpg")
            im.save(f, **({"optimize": True} if look == "ipad" else {"quality": 90}))
            files.append(f)
    if "pdf" in looks:
        from p9.pdf import write
        f = f"{out}.pdf"
        write([{"spec": p.paper, "log": p.pen.log, "kind": pen, "images": getattr(p, "images", []),
                "ink": tuple(PH.ink_rgb(ink, p.paper, pen, default=(18, 18, 20)))} for p in doc.pages], f)
        files.append(f)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None, help="a person's profile (data/p3/<name>)")
    ap.add_argument("--preset", default=None,
                    choices=["neat", "hurried", "round", "tall", "wide", "slanted", "cursive", "upright", "big", "small",
                             "neat_slim", "neat_round", "neat_slant", "neat_square", "neatest", "kai", "wenkai", "yozai", "xiaolai", "yozaipen"],
                    help="a preset hand (P10): 工整 潦草 圆润 瘦长 扁宽 右斜 连笔 方正 字大 字小 "
                         "工整清秀 工整圆润 工整右斜 工整楷正 最工整 楷书工整 文楷工整（后两套的汉字来自开源字体）")
    ap.add_argument("--md", required=True, help="Markdown (.md) or LaTeX (.tex) file")
    ap.add_argument("--header", default=None, help="written at the top of the first page, e.g. '张三 2023010101 大学物理'")
    ap.add_argument("--page-numbers", action="store_true", help="a page number at the bottom of each page")
    ap.add_argument("--strikeouts", type=float, default=0.0,
                    help="share of Chinese characters / English words written wrong first and crossed out (0 = none)")
    ap.add_argument("--strike-style", default="auto", choices=["auto", "single", "double", "scribble"],
                    help="strikeout drawing style: auto (mixed), single, double, or scribble")
    ap.add_argument("--figure-style", default="freehand", choices=["freehand", "ruler"],
                    help="figures: freehand, or straight lines drawn with a ruler")
    ap.add_argument("--figure-wobble", type=float, default=1.0,
                    help="hand wobble multiplier for freehand figures (default 1.0)")
    ap.add_argument("--engine", default="tex", choices=["tex", "mathtext"],
                    help="tex: pandoc reader + XeLaTeX formula layout (P6); mathtext: the P5 reader and layout")
    ap.add_argument("--paper", default="ruled_cream", help="a template of p1.page.PAPERS (python -m p9.papers lists them)")
    ap.add_argument("--look", nargs="+", default=["ipad"], choices=["ipad", "pdf", "photo", "scan", "scanapp"])
    ap.add_argument("--pen", default="gel", choices=["gel", "ballpoint", "fountain", "pencil"])
    ap.add_argument("--pen-width", type=float, default=1.0, help="x the person's own pen width")
    ap.add_argument("--ink", default=None, help="black gel blue darkblue red green, or r,g,b (default: the paper's)")
    ap.add_argument("--stock", default=None, choices=["print", "spiral", "exercise", "notebook", "scratch", "legal"])
    ap.add_argument("--deform", default=None, choices=["flat", "curl", "crease", "wrinkle", "corner"])
    ap.add_argument("--background", default=None, choices=["wood", "white_desk", "cloth", "book", "stack"])
    ap.add_argument("--light", default=None, choices=["daylight", "lamp", "shadow", "flash", "classroom", "warm_desk"])
    ap.add_argument("--scan-mode", default="color", choices=["color", "gray", "bw"], help="scanapp filter")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-calib", action="store_true")
    ap.add_argument("--pages", type=int, default=None,
                    help="at most this many pages: stop at the last whole block that fits (full last page)")
    from p3.messy import MESSY_PRESETS, resolve_messy
    ap.add_argument("--messy", default="1.0",
                    help=f"irregularity: 0 tidy, 1 own level, 2 hurried (up to 3), or preset ({', '.join(MESSY_PRESETS)})")
    ap.add_argument("--messy-text", type=float, default=None, help="text rows only (default: --messy)")
    ap.add_argument("--messy-math", type=float, default=None, help="formulas only (default: --messy)")
    a = ap.parse_args()
    if a.preset:
        a.name = f"preset_{a.preset}"
    if not a.name:
        ap.error("give --name (a person's profile) or --preset")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    try:
        base_mt, base_mm = resolve_messy(a.messy)
    except ValueError as e:
        ap.error(str(e))
    mt = base_mt if a.messy_text is None else a.messy_text
    mm = base_mm if a.messy_math is None else a.messy_math
    prof = Profile(a.name, use_calib=not a.no_calib, messy=(mt, mm))
    files, doc = write_doc(prof, open(a.md, encoding="utf-8").read(), a.paper, a.seed, a.out, a.look, a.pages,
                           fmt="latex" if a.md.endswith(".tex") else "markdown", engine=a.engine,
                           figure_style=a.figure_style, header=a.header, page_numbers=a.page_numbers,
                           strike_rate=a.strikeouts, pen=a.pen, pen_scale=a.pen_width,
                           ink=tuple(int(v) for v in a.ink.split(",")) if a.ink and "," in a.ink else a.ink,
                           scene={k: v for k, v in (("stock", a.stock), ("deform", a.deform),
                                                    ("background", a.background), ("light", a.light)) if v},
                           scan_mode=a.scan_mode, base_dir=os.path.dirname(os.path.abspath(a.md)),
                           strike_style=a.strike_style, figure_wobble=a.figure_wobble)
    print(f"{len(doc.pages)} page(s):", " ".join(files))


if __name__ == "__main__":
    main()
