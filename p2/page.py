"""P2 page composer: the P1 compositor with per-user glyph sources and the page-style vector.

Modes
  p1v3        the current pipeline: the user's SDT Chinese; letters, digits and operators from the
              default MathWriting selection (p1.select_symbols); P1 metrics and one random extra slant
  p2_nostyle  glyph layer only: the user's own kit digits (by class; SDT English for missing classes),
              SDT English letters styled by those digits, default operators; P1 metrics and slant
  p2          both layers: as p2_nostyle, plus the page-style vector (B2) -- digit height relative to
              Chinese, digit baseline offset, gaps after Chinese and after digits, operators sheared to
              the user's digit slant, no extra slant on the user's own or SDT glyphs

Every placed glyph is recorded with its strokes in page pixels, for p2.eval.
"""
import math
import pickle
import random
import re

import numpy as np

from bench.glyph_features import char_features
from p1.page import EM, LABEL, METRIC, Page, Pen, cjk_punct, glyph_class

HC = 1.03          # Chinese ink height in em as P1 actually places it (measured on composed pages)
CJK_BOTTOM = 0.065 # Chinese ink bottom below the baseline, em


def kind_of(ch):
    if "一" <= ch <= "鿿":
        return "cjk"
    if ch.isascii() and ch.isdigit():
        return "digit"
    if ch.isascii() and ch.isalpha():
        return "latin"
    return "op"


def warp(strokes, rng, amp):
    """Smooth random deformation of a glyph: a low-frequency displacement field (amp x glyph
    size) plus a small shift of each stroke, so a reused glyph is not an exact copy."""
    P = np.concatenate(strokes)
    lo, hi = P.min(0), P.max(0)
    h = max(hi[1] - lo[1], hi[0] - lo[0], 1e-6)
    W = rng.normal(0, 1.0, (4, 2))
    ph = rng.uniform(0, 2 * np.pi, (4, 2))
    A = rng.normal(0, amp / 2, (4, 2)) * h
    out = []
    for s in strokes:
        u = (s - lo) / h
        d = sum(A[j] * np.sin(2 * np.pi * (u @ W[j])[:, None] + ph[j]) for j in range(4))
        out.append(s + d + rng.normal(0, amp * 0.3 * h, 2))
    return out


def _group_end(latex, i):
    """Index just past the brace group (or single token) starting at or after i."""
    while i < len(latex) and latex[i].isspace():
        i += 1
    if i < len(latex) and latex[i] == "{":
        depth, j = 1, i + 1
        while j < len(latex) and depth:
            depth += {"{": 1, "}": -1}.get(latex[j], 0)
            j += 1
        return j
    if i < len(latex) and latex[i] == "\\":
        j = i + 1
        while j < len(latex) and latex[j].isalpha():
            j += 1
        return j
    return min(i + 1, len(latex))


def display_fracs(latex):
    """Outermost \\frac as \\dfrac (display size); a fraction inside another fraction keeps TeX's
    smaller size, as people write it. Not under a root: the handwritten radical cannot stretch that
    tall without distortion (p1.formula)."""
    keep = []                                   # spans of \sqrt arguments and of outer fractions
    for m in re.finditer(r"\\sqrt\s*\{", latex):
        keep.append((m.end(), _group_end(latex, m.end() - 1)))
    out, last = [], 0
    for m in re.finditer(r"\\frac(?=[{\s])", latex):
        out.append(latex[last:m.start()])
        if any(a <= m.start() < b for a, b in keep):
            out.append(m.group(0))
        else:
            out.append("\\dfrac")
            keep.append((m.end(), _group_end(latex, _group_end(latex, m.end()))))
        last = m.end()
    return "".join(out) + latex[last:]


class Source:
    """digit_mode: "own" (the user's kit digit when the class exists, else SDT English),
    "sdt" (SDT English variants only), "mix" (own or SDT with equal probability when both exist).
    Own digits are drawn from gen["own_warp"] when present and warp_pool is on: recogniser-guarded
    warps of the kit digits (p2.generate.warp_pool), so a reused glyph is never the same twice and
    stays as legible as real handwriting. Otherwise (and for own operators) warp_amp is an unguarded
    warp at placement. warp_pool=False, warp_amp=0 is the v1 behaviour."""

    def __init__(self, user, gen, mw_sel, mode, rng, digit_mode="own", warp_amp=0.02, warp_pool=True):
        self.u, self.g, self.mw, self.mode, self.rng = user, gen, mw_sel, mode, rng
        self.digit_mode, self.warp_amp = digit_mode, warp_amp
        self.pool = gen.get("own_warp", {}) if warp_pool else {}
        self.last = None
        self.own = {}
        for ch, s in user["kit_digits"]:
            self.own.setdefault(ch, []).append(s)
        self.own_ops = {}
        for ch, s in user.get("kit_ops", []):          # operators the user wrote on the glyph sheet (B3)
            self.own_ops.setdefault(ch, []).append(s)
        self.ops_pool = gen.get("ops_warp", {}) if warp_pool else {}     # P3: guarded warps of the own symbols

    def _pick(self, pool):
        self.last = int(self.rng.integers(len(pool)))
        return [np.asarray(s, np.float64) for s in pool[self.last]]

    def sample(self, ch):
        if ch in "，：。、":
            return cjk_punct(ch, self.rng), "punct"
        if ch in "'\u2018\u2019\"\u201c\u201d":          # apostrophe and quotes: one or two short ticks
            n = 2 if ch in '"\u201c\u201d' else 1
            out = []
            for k in range(n):
                x0 = k * 0.45 + self.rng.uniform(-0.05, 0.05)
                t = np.linspace(0, 1, 8)[:, None]
                a = np.array([x0 + 0.12, 0.0])
                b = np.array([x0 + self.rng.uniform(-0.08, 0.0), 1.0])
                bend = np.array([0.08, 0.0]) * np.sin(np.pi * t)
                out.append(a + (b - a) * t + bend)
            return out, "punct"
        k = kind_of(ch)
        if k == "cjk":
            own = self.g.get("own_cjk", {}).get(ch) if self.mode != "p1v3" else None
            if own:                                   # P3: a character the user has written themselves
                s = self._pick(own)
                return (warp(s, self.rng, 0.02) if len(own) < 3 else s), "own_zh"
            return self._pick(self.g["cjk"][ch]), "sdt_zh"
        if self.mode != "p1v3":
            if k == "digit" and ch in self.own:
                sdt = self.g["en"].get(ch)
                use_sdt = sdt and (self.digit_mode == "sdt" or (self.digit_mode == "mix" and self.rng.random() < 0.5))
                if not use_sdt:
                    if self.pool.get(ch):
                        return self._pick(self.pool[ch]), "own"
                    s = self._pick(self.own[ch])
                    if self.warp_amp > 0:
                        return warp(s, self.rng, self.warp_amp), "own"
                    return s, "own"
            if k == "latin" and self.pool.get(ch):       # P3: a letter the user wrote on the sheet
                return self._pick(self.pool[ch]), "own"
            if k in ("digit", "latin") and self.g["en"].get(ch):
                return self._pick(self.g["en"][ch]), "sdt_en"
            if k == "op" and self.ops_pool.get(ch):
                return self._pick(self.ops_pool[ch]), "own_op"
            if k == "op" and ch in self.own_ops:
                s = self._pick(self.own_ops[ch])
                return (warp(s, self.rng, self.warp_amp) if self.warp_amp > 0 else s), "own_op"
        pool = self.mw.get(LABEL.get(ch, ch))
        if not pool:
            raise KeyError(ch)
        return self._pick(pool), "mw"


ACCENTS = {"\u0301": "acute", "\u0300": "grave", "\u0308": "umlaut", "\u0302": "circ", "\u0303": "tilde",
           "\u030C": "caron", "\u030A": "ring", "\u0304": "macron"}


def accent_split(ch):
    """'è' -> ('e', ['grave']); anything else -> (ch, [])"""
    import unicodedata
    if ch.isascii() or "LATIN" not in unicodedata.name(ch, ""):
        return ch, []
    d = unicodedata.normalize("NFD", ch)
    marks = [ACCENTS[c] for c in d[1:] if c in ACCENTS]
    return (d[0], marks) if d[0].isascii() and marks and len(marks) == len(d) - 1 else (ch, [])


def is_cjk_ch(c):
    return "\u3400" <= c <= "\u9fff" or "\uf900" <= c <= "\ufaff"


class StylePage(Page):
    def __init__(self, source, pen, seed, style=None):
        super().__init__(source, pen, seed, slant=None)
        self.src, self.style = source, style
        self.glyphs = []
        self.line_id = 0
        self.strike_style = "auto"
        if style is not None:
            self.slant = 0.0
            pop = {"rel_h_digit": 0.68, "base_off_digit": -0.14, "gap_digit": 0.14, "gap_cjk": 0.17, "slant_cjk": 7.4}
            st = dict(style)
            for k, v in pop.items():
                if not np.isfinite(st.get(k, np.nan)):
                    st[k] = v
            if not np.isfinite(st.get("slant_digit", np.nan)):
                st["slant_digit"] = st["slant_cjk"]       # too few digits in the kit: use the Chinese slant
            self.style = st

    def crossed_out(self, ch, x, baseline, em):
        """write a wrong character where ch goes, cross it out (single, double, or scribble; auto picks
        one at random per strikeout), and return where ch now starts"""
        if kind_of(ch) == "cjk":
            pool = [c for c in list(self.src.g.get("own_cjk", {})) + list(self.src.g.get("cjk", {})) if c != ch]
        else:
            pool = [c for c in "aceimnorstu" if c != ch.lower()]
        if not pool:
            return x
        wrong = self.rng.choice(pool)
        try:
            wd = self.place(wrong, x, baseline, em)
        except KeyError:
            return x
        g = self.glyphs[-1]
        P = np.concatenate(g["strokes"])
        x0, y0, x1, y1 = P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()
        h = max(y1 - y0, 0.25 * em)
        style = getattr(self, "strike_style", "auto")
        if style == "auto" or style not in ("single", "double", "scribble"):
            style = self.rng.choice(["single", "double", "scribble"])
        out = []
        if style == "single":
            t = np.linspace(0, 1, 10)[:, None]
            y_c = y0 + h * self.rng.uniform(0.38, 0.62)
            tilt = self.rng.uniform(0.14, 0.34) * h * self.rng.choice([-1, 1])
            a = np.array([x0 - 0.10 * em, y_c + tilt])
            c = np.array([x1 + 0.10 * em, y_c - tilt])
            bow = np.array([0.0, self.rng.uniform(-0.05, 0.05) * em]) * np.sin(np.pi * t)
            out.append(a + (c - a) * t + bow)
        elif style == "double":
            t = np.linspace(0, 1, 10)[:, None]
            y_c = y0 + h * self.rng.uniform(0.42, 0.58)
            tilt = self.rng.uniform(-0.18, 0.18) * h
            sep = max(0.13 * em, 0.24 * h)
            for k in (-0.5, 0.5):
                yy = y_c + k * sep + self.rng.uniform(-0.02, 0.02) * em
                a = np.array([x0 - self.rng.uniform(0.06, 0.12) * em, yy + tilt + self.rng.uniform(-0.04, 0.04) * em])
                c = np.array([x1 + self.rng.uniform(0.06, 0.12) * em, yy - tilt + self.rng.uniform(-0.04, 0.04) * em])
                bow = np.array([0.0, self.rng.uniform(-0.03, 0.03) * em]) * np.sin(np.pi * t)
                out.append(a + (c - a) * t + bow)
        else:                                        # a natural back-and-forth zigzag scribble over the box
            n = self.rng.randint(5, 8)
            xs = np.linspace(x0 - 0.06 * em, x1 + 0.06 * em, n * 2)
            pts = []
            for idx, xx in enumerate(xs):
                dx = self.rng.uniform(-0.04, 0.04) * em
                yy = (y0 + h * self.rng.uniform(-0.05, 0.18)) if idx % 2 == 0 else (y1 - h * self.rng.uniform(-0.05, 0.18))
                pts.append([xx + dx, yy])
            out.append(np.array(pts, dtype=np.float64))
        dark = self.rng.uniform(0.88, 1.0)
        for q in out:
            self.pen.stroke(q.astype(np.float64), dark=dark)
            g["strokes"].append(q.astype(np.float64))
        g["kind"] = "crossed"
        return x + wd + 0.3 * em

    def add_accent(self, marks, em):
        """draw accent marks over the last placed glyph (its strokes are extended)"""
        g = self.glyphs[-1]
        P = np.concatenate(g["strokes"])
        x0, y0, x1, y1 = P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()
        cx, w_ = (x0 + x1) / 2 + 0.05 * em, max(x1 - x0, 0.3 * em)
        top = y0 - 0.12 * em                         # the mark's bottom, a little above the letter
        h = 0.18 * em
        r = lambda: self.rng.uniform(-0.015, 0.015) * em
        out = []
        for m in marks:
            if m == "acute":
                out.append(np.array([[cx - 0.08 * em + r(), top + r()], [cx + 0.1 * em + r(), top - h + r()]]))
            elif m == "grave":
                out.append(np.array([[cx - 0.1 * em + r(), top - h + r()], [cx + 0.08 * em + r(), top + r()]]))
            elif m in ("circ", "caron"):
                s = -1 if m == "circ" else 1
                yb, yt = (top, top - h) if m == "circ" else (top - h, top)
                out.append(np.array([[cx - 0.14 * em, yb], [cx + r(), yt], [cx + 0.14 * em, yb]]))
            elif m in ("tilde", "macron"):
                t = np.linspace(0, 1, 10)
                yy = top - 0.5 * h + (0.06 * em * np.sin(t * 2 * np.pi) if m == "tilde" else 0 * t)
                out.append(np.stack([cx - 0.18 * em + 0.36 * em * t, yy], 1))
            elif m == "umlaut":
                for dx in (-0.1, 0.1):
                    out.append(np.array([[cx + dx * em, top - 0.5 * h], [cx + dx * em + 0.02 * em, top - 0.5 * h + 0.02 * em]]))
            elif m == "ring":
                a = np.linspace(0, 2 * np.pi, 12)
                out.append(np.stack([cx + 0.07 * em * np.cos(a), top - 0.5 * h + 0.07 * em * np.sin(a)], 1))
        dark = self.rng.uniform(0.88, 1.0)
        for q in out:
            q = q.astype(np.float64)
            self.pen.stroke(q, dark=dark)
            g["strokes"].append(q)

    def steady(self):
        """1 = the usual small per-glyph and per-row jitters; a neatest preset (P10, kit style
        "steady") scales them down. Always the same random draws, so other hands are unchanged."""
        return self.style.get("steady", 1.0) if self.style is not None else 1.0

    def place(self, ch, x, baseline, em):
        strokes, origin = self.src.sample(ch)
        cls = glyph_class(ch)
        k_ = kind_of(ch)
        top, bot = METRIC[cls]
        p = np.concatenate(strokes)
        lo, hi = p.min(0), p.max(0)
        w, h = max(hi[0] - lo[0], 1e-6), max(hi[1] - lo[1], 1e-6)
        st = self.style
        if st is not None and cls != "cjk":
            # non-Chinese boxes: P1 metrics scaled so a digit is rel_h_digit x the Chinese ink height,
            # with the digit bottom offset from the Chinese bottom by base_off_digit
            f = st["rel_h_digit"] * HC / 0.66
            base = baseline + CJK_BOTTOM * em + st["base_off_digit"] * HC * em
            top_y, bot_y = base + top * em * f, base + bot * em * f
        else:
            f = 1.0
            top_y, bot_y = baseline + top * em, baseline + bot * em
        box_h = bot_y - top_y
        irr = getattr(self, "irreg", None)
        word = getattr(self, "word", None) if getattr(self, "in_word", False) else None
        if word is not None:                    # a letter in an English word (see write)
            size_j = word["size"] * (math.exp(self.rng.gauss(0, 0.12 * irr["size_sd"])) if irr else 1.0)
        else:
            size_j = math.exp(self.rng.gauss(0, irr["size_sd"] * (1.0 if cls == "cjk" else 0.6))) if irr else 1.0
        if cls == "cjk":
            ev = getattr(self, "cjk_even", 0.0)
            # tidy writers make every character look equally big: scale by the box's mean side
            # rather than its longest (wide, dense characters are not shrunk), longest side capped
            ref = (1 - ev) * max(w, h) + ev * max(math.sqrt(w * h), max(w, h) / 1.18)
            k = 1.04 * em / ref * (size_j if irr else self.rng.uniform(0.94, 1.04))
        else:
            k = box_h / h * (size_j if irr else self.rng.uniform(0.93, 1.06))
            k = min(k, (1.0 if cls != "eq" else 0.62) * em * f / w)
            k *= getattr(self, "label_scale", {}).get(ch, 1.0)   # the person's own relative size (p3.words)
        sd = self.steady()
        if word is not None:
            th = math.radians(self.rng.uniform(-0.7, 0.7) * sd)
            sh = self.slant + word["slant"] + self.rng.uniform(-0.012, 0.012) * sd
        else:
            th = math.radians(self.rng.uniform(-2.0, 2.0) * sd)
            sh = self.slant + self.rng.uniform(-0.04, 0.04) * sd
        if st is not None and origin == "mw" and k_ == "op":
            cur = char_features(strokes)["slant"]
            if np.isfinite(cur):
                sh += math.tan(math.radians(st["slant_digit"])) - math.tan(math.radians(cur))
        cy_box = (top_y + bot_y) / 2 + self.rng.uniform(-0.02, 0.02) * em * sd
        out = []
        for s in strokes:
            q = (s - (lo + hi) / 2) * k
            q = q @ np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
            q[:, 0] -= sh * q[:, 1]
            out.append(q)
        left = np.concatenate(out)[:, 0].min()
        for q in out:
            q[:, 0] += x - left
            q[:, 1] += cy_box
        dark = self.rng.uniform(0.88, 1.0)
        for q in out:
            self.pen.stroke(q, dark=dark)
        P = np.concatenate(out)
        self.boxes.append({"ch": ch, "box": [int(P[:, 0].min()) - 3, int(P[:, 1].min()) - 3,
                                             int(P[:, 0].max()) + 4, int(P[:, 1].max()) + 4]})
        self.glyphs.append({"ch": ch, "kind": k_, "origin": origin, "strokes": [q.copy() for q in out],
                            "line": self.line_id, "src": (origin, ch, self.src.last)})
        return P[:, 0].max() - P[:, 0].min()

    # ------------------------------------------------------------ formulas
    # A formula ($...$ inside a line) is laid out by TeX (p1.formula) at the size that makes its
    # digits as tall as the page's digits, on the page's digit baseline, and drawn by the same
    # pen. self.math is a p1.formula.Writer over the page's symbol pool (p2.pools).

    def math_scale(self, em):
        return em * (self.style["rel_h_digit"] * HC / 0.66 if self.style is not None else 1.0)

    def math_base(self, baseline, em):
        if self.style is None:
            return baseline
        return baseline + CJK_BOTTOM * em + self.style["base_off_digit"] * HC * em

    def hand_tex(self, latex):
        """Fractions inside a line: many people write them as large as displayed ones ("display",
        the default); others write them small, about one line high ("text": TeX's inline size).
        p3.calibrate picks the one closer to the person's own inline fractions."""
        if getattr(self, "inline_frac", "display") == "text":
            return latex
        return display_fracs(latex)

    def math_extent(self, latex, em):
        from p1.formula import extent, layout_any
        e = extent(*layout_any(self.hand_tex(latex), self.math_scale(em)))
        return e if e is not None else (0.0, 0.0, 0.0, 0.0)

    def place_math(self, latex, x, baseline, em):
        if self.style is not None and "steady" in self.style:
            self.math.jitter = self.style["steady"]      # formula glyphs' own size/turn jitter (p1.formula)
        strokes, missing = self.math.strokes(self.hand_tex(latex), em=self.math_scale(em))
        if missing:                       # write the rest, say what was left out (P7 fills these in)
            warned = getattr(self, "_missing_warned", set())
            new = [c for c in missing if c not in warned]
            if new:
                print(f"no handwriting for {new} (in {latex[:60]}), left out", flush=True)
            self._missing_warned = warned | set(missing)
        if not strokes:
            return 0.0
        P = np.concatenate(strokes)
        d = np.array([x - P[:, 0].min(), self.math_base(baseline, em)])
        out = [q + d for q in strokes]
        dark = self.rng.uniform(0.88, 1.0)
        for q in out:
            self.pen.stroke(q, dark=dark)
        P = np.concatenate(out)
        self.boxes.append({"ch": f"${latex}$", "box": [int(P[:, 0].min()) - 3, int(P[:, 1].min()) - 3,
                                                       int(P[:, 0].max()) + 4, int(P[:, 1].max()) + 4]})
        self.glyphs.append({"ch": latex, "kind": "math", "origin": "formula", "strokes": out, "line": self.line_id,
                            "src": None})
        return P[:, 0].max() - P[:, 0].min()

    def set_paper(self, name, hc_over_spacing=0.69, bottom_above_rule=0.07, start_offset_mm=2.3):
        """Write on ruled paper (p1.page.PAPERS): Chinese ink height = hc_over_spacing x the ruling
        spacing, the Chinese bottom bottom_above_rule x spacing above its ruling, rows start
        start_offset_mm right of the ruling's left end (the user's habits, p3.homework style)."""
        from p1.page import DPI, PAPERS, paper_rules
        spec = PAPERS[name]
        self.paper = spec
        mm = DPI / 25.4
        k = spec.get("line_every", 1)          # squared paper: one line of writing every k squares
        sp = spec["spacing_mm"] * mm * k
        self.rules = paper_rules(spec)[::k]
        self.em = hc_over_spacing * sp / HC
        self.bottom_above = bottom_above_rule * sp
        left = spec["columns_mm"][0][0] if not spec.get("margin_mm") else spec["margin_mm"]
        self.x0 = (left + start_offset_mm) * mm + self.rng.uniform(0, 1.0) * mm
        self.y = self.rules[0] + 0.2 * sp

    def line(self, text, indent):
        if getattr(self, "rules", None):
            return self.ruled_line(text, indent)
        if "$" not in text:
            return super().line(text, indent)
        asc, desc = 0.80 * EM, self.rng.uniform(0.54, 0.62) * EM
        off = self.math_base(0.0, EM)
        for seg in text.split("$")[1::2]:
            x0, top, x1, bot = self.math_extent(seg, EM)
            asc = max(asc, -(top + off) + 0.30 * EM)
            desc = max(desc, bot + off + 0.36 * EM)
        base = self.y + asc
        g0 = len(self.glyphs)
        self.write(text, self.x0 + indent * EM + self.rng.uniform(-0.03, 0.03) * EM, base, EM)
        self.y = base + desc
        if desc > 0.9 * EM:                       # a fraction: clear its real ink, as on ruled paper
            self.y = max(self.y, self._ink_bottom(g0) + 0.45 * EM)

    def ruled_line(self, text, indent):
        """Put the line on the first ruling that leaves room for its ascent below the previous line."""
        em = self.em
        asc, desc = 0.80 * em, 0.30 * em
        # how high this line's ink really reaches: Chinese (HC - CJK_BOTTOM) = 0.97 em, not the 0.8 em
        # the rulings are chosen with (rows of a big hand nearly touch; that is fine between plain rows)
        reach = (HC - CJK_BOTTOM) * em if any(is_cjk_ch(c) for c in re.sub(r"\$[^$]*\$", "", text)) else 0.0
        # how far right this line will reach, roughly (as p3.write.text_width)
        wide = sum(1.2 if is_cjk_ch(c) else 0.32 if c == " " else 0.62 for c in "".join(text.split("$")[0::2])) * em
        if "$" in text:
            off = self.math_base(0.0, em)
            for seg in text.split("$")[1::2]:
                x0, top, x1, bot = self.math_extent(seg, em)
                wide += x1 - x0 + 0.3 * em
                # written formulas come out ~13-15% taller than TeX's box (P10: a fraction's
                # numerator reached into the line above on narrow rulings)
                asc = max(asc, -(top + off) * 1.15 + 0.05 * em)
                desc = max(desc, (bot + off) * 1.15 + 0.05 * em)
        # below a deep fraction (P12: its denominator ran into the next row): clear its real ink where
        # this line will be written (a short line at the left need not clear a fraction at the right)
        deep = getattr(self, "deep", None)
        xs = self.x0 + indent * em
        low = max([b for a0, a1, b in deep[1] if a1 > xs - 0.3 * em and a0 < xs + 1.1 * wide + 0.5 * em],
                  default=None) if deep is not None and deep[0] == self.y else None
        for ry in self.rules:
            base = ry - self.bottom_above - CJK_BOTTOM * em + self.rng.uniform(-0.03, 0.03) * em * self.steady()
            clear = low is None or base - max(asc, reach) >= low + 0.05 * em
            # a small fraction or a superscript may reach into the gap above the ruling, as people let
            # it, rather than leave a whole ruling empty
            if base - asc >= self.y - 0.10 * em and clear:
                break
        tall = desc > 0.45 * em                   # a fraction, a lower limit: deeper than any descender
        x = self.x0 + indent * em + self.rng.uniform(-0.03, 0.03) * em * self.steady()
        irr = getattr(self, "irreg", None)
        if irr:                                   # rows do not all start at the same place
            # the person's start_sd is measured over all their rows (new items, notes set in); the
            # continuation lines of one paragraph start much more alike (P7: English lines jumped)
            sd = min(irr["start_sd"], 0.25) if getattr(self, "continuing", False) else irr["start_sd"]
            if getattr(self, "latin_par", False):  # English paragraphs: first lines also start alike
                sd = min(sd, 0.5)
            if getattr(self, "list_item", False):  # numbered items: people line up "1." "2." (P12 demo)
                sd = min(sd, 0.15)
            x += abs(self.rng.gauss(0, sd)) * HC * em
        g0 = len(self.glyphs)
        self.write(text, x, base, em)
        self.y = max(base + desc, ry)
        # a fraction, a lower limit (deeper than any descender): the next row checks its real ink, stroke
        # by stroke; kept with the y it belongs to, so a new column or page does not inherit it
        self.deep = (self.y, [(q[:, 0].min(), q[:, 0].max(), q[:, 1].max()) for g in self.glyphs[g0:]
                              for q in g["strokes"] if len(q) and q[:, 1].max() > base + 0.30 * em]) if tall else None

    def _ink_bottom(self, g0):
        ys = [q[:, 1].max() for g in self.glyphs[g0:] for q in g["strokes"] if len(q)]
        return max(ys) if ys else -1e9

    def write(self, text, x, baseline, em, drift=True):
        self.line_id += 1
        if self.style is None and "$" not in text:
            return super().write(text, x, baseline, em, drift)
        st = self.style
        start, prev = x, ""
        sd = self.steady()
        amp = self.rng.uniform(0.010, 0.025) * em * sd if drift else 0
        phase = self.rng.uniform(0, 6.28)
        rise = math.tan(math.radians(self.rng.uniform(-0.5, 0.3) * sd))
        irr = getattr(self, "irreg", None)
        if irr:                                   # the user's own row tilt (p3.irregular)
            rise = math.tan(math.radians(self.rng.gauss(irr["tilt_mean"], irr["tilt_sd"])))
        for i, part in enumerate(text.split("$")):
            if i % 2 == 1:                                         # a formula
                b = baseline + amp * math.sin(phase + (x - start) / em * 0.55) + (x - start) * rise
                if prev and prev != " ":
                    x += em * 0.12
                x += self.place_math(part, x, b, em) + em * 0.14 * self.rng.uniform(0.8, 1.25)
                prev = "$"
                continue
            for ci, ch in enumerate(part):
                nxt = part[ci + 1] if ci + 1 < len(part) else ""
                if ch == " ":
                    # between English words a space about an x-height wide; elsewhere (around numbers,
                    # Chinese) narrower
                    wordy = prev.isascii() and prev.isalpha() or nxt.isascii() and nxt.isalpha()
                    x += em * (self.rng.uniform(0.40, 0.50) if wordy else self.rng.uniform(0.28, 0.36))
                    prev = ch
                    continue
                if ch in "=+×" or prev in "=+×":
                    x += em * 0.07
                if ch in "，。、" and prev:
                    x -= em * 0.05
                b = baseline + amp * math.sin(phase + (x - start) / em * 0.55) + (x - start) * rise
                latin = ch.isalpha() and not is_cjk_ch(ch)
                if latin and not (prev.isalpha() and not is_cjk_ch(prev)):
                    # a new English word: written in one go, its letters share one size, one height
                    # above the line and one slant; each letter varies only a little around them
                    self.word = {"size": math.exp(self.rng.gauss(0, 0.3 * irr["size_sd"])) if irr else 1.0,
                                 "base": self.rng.gauss(0, 0.5 * irr["base_sd"]) * HC * em if irr else 0.0,
                                 "slant": self.rng.uniform(-0.03, 0.03) * sd}
                self.in_word = latin
                if latin and irr:
                    b += self.word["base"] + self.rng.gauss(0, 0.2 * irr["base_sd"]) * HC * em
                elif irr:                         # each character a little above or below the row's line
                    b += self.rng.gauss(0, irr["base_sd"]) * HC * em * (1.0 if kind_of(ch) == "cjk" else 0.6)
                rate = getattr(self, "strike_rate", 0.0)
                starts_word = latin and not (prev.isalpha() and not is_cjk_ch(prev))
                if rate and (kind_of(ch) == "cjk" or starts_word) and self.rng.random() < rate:
                    x = self.crossed_out(ch, x, b, em)   # a slip: a wrong character, crossed out, then the right one
                try:
                    base, marks = accent_split(ch)
                    if marks:                     # è é ü ô ñ: the plain letter, then the mark drawn over it
                        wd = self.place(base, x, b, em)
                        self.add_accent(marks, em)
                        ch = base
                    else:
                        wd = self.place(ch, x, b, em)
                except KeyError:                  # a character no pool has: leave a gap, say so once
                    warned = getattr(self, "_missing_warned", set())
                    if ch not in warned:
                        print(f"no handwriting for {ch!r} in text, left out", flush=True)
                    self._missing_warned = warned | {ch}
                    x += 0.5 * em
                    prev = ch
                    continue
                if st is not None:
                    gap = (st["gap_cjk"] if kind_of(ch) == "cjk" else st["gap_digit"]) * HC
                    if st.get("gap_dd") is not None and (ch.isdigit() or ch == ".") and (nxt.isdigit() or nxt == ".") \
                            and (ch.isdigit() or nxt.isdigit()):
                        gap = st["gap_dd"] * HC   # inside a number: the person's own digit-to-digit gap (p6.spacing)
                else:
                    gap = 0.16 if kind_of(ch) == "cjk" else 0.11
                if ch in "，：。、":
                    gap = 0.42
                nxt_b = accent_split(nxt)[0] if nxt else nxt
                if ch.isascii() and ch.isalpha() and nxt_b.isascii() and (nxt_b.isalpha() or nxt_b in "'.,;:!?"):
                    # inside an English word the letters nearly touch (people join them); the digit gap
                    # and the Chinese-row spread are not for words
                    x += wd + em * max(0.0, self.rng.gauss(0.05, 0.02 * (1 + (irr or {}).get("gap_sd", 0.5))))
                elif irr and kind_of(ch) == "cjk":
                    gap *= irr["gap_scale"] * max(0.05, 1 + self.rng.gauss(0, irr["gap_sd"]))
                    x += wd + em * max(gap, 0.0)
                elif irr:                         # within a number people write tight: the Chinese-row spread is not theirs
                    gap *= max(0.3, 1 + self.rng.gauss(0, 0.3 * irr["gap_sd"]))
                    x += wd + em * max(gap, 0.0)
                else:
                    x += wd + em * max(gap, 0.03) * self.rng.uniform(0.8, 1.25)
                prev = ch
        return x - start


def compose(user, gen, mw_sel, mode, seed, out_png=None, **src_kw):
    rng = np.random.default_rng(seed)
    src = Source(user, gen, mw_sel, mode, rng, **src_kw)
    page = StylePage(src, Pen(4.0, seed), seed, style=user["style"] if mode == "p2" else None)
    page.rng = random.Random(seed)
    page.build()
    if out_png:
        page.render(out_png, seed)
    return page.glyphs
