"""P6b: lay formulas out with real TeX (XeLaTeX + unicode-math, STIX Two Math) instead of
matplotlib's mathtext, which has no align/cases/arrays, no \\text{中文}, no mhchem or siunitx.

Every formula of a batch is set in its own box and shipped out as its own PDF page; the box's
width, height and depth go to a side file. PyMuPDF then reads each page: every glyph's Unicode
code point, font, glyph id and origin (get_texttrace), and every rule (fraction bars, root
overbars: get_drawings). The glyph's ink box comes from its outline in the original font file
(fontTools), so the result has the same form as p1.formula.layout:

  glyphs: [{"cp", "font", "box": [x0, y0, x1, y1], "size"}]   rules: [[x0, y0, x1, y1]]
  y points down, the baseline is y = 0, units are px for the given em (em = 10 pt body size)

Details the page writer relies on:
  * math italic letters (U+1D44E ...) become plain code points with "Italic" in the font name
    (double-struck, script and fraktur keep their own code point and carry the plain one as alt_cp)
  * size variants of delimiters and delimiters assembled from pieces (U+239B ...) come out as
    one glyph whose font starts with "STIXSize", so the writer stretches one handwritten sample
  * matrix cells are tagged ("cell": (row, col)) by colouring each cell almost black in TeX
  * \\sum, \\prod, \\lim, \\max ... always take their limits above and below, as mathtext did and as
    people write them by hand

Layouts are cached in em units (memory and data/p6/texmath_cache.pkl), so each distinct formula
is compiled once; prefetch() compiles all formulas of a document in one XeLaTeX run.

  python -m p6.texmath "\\frac{a}{b}" "\\begin{pmatrix}1&2\\\\3&4\\end{pmatrix}"   # print layouts
"""
import hashlib
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata

VERSION = 16                   # bump when the reading of a page changes: old cache entries are ignored
PT = 10.0                     # body font size in TeX pt; the caller's em corresponds to it
BP2PT = 72.27 / 72.0          # PDF units (bp) -> TeX pt
MARGIN = 10.0                 # pt around each box on its page

PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage{amsmath}
\usepackage{mathtools}
\usepackage{xcolor}
\usepackage[version=4]{mhchem}
\usepackage{siunitx}
\usepackage{physics}
\usepackage{unicode-math}
\IfFileExists{cancel.sty}{\usepackage{cancel}}{}
\IfFileExists{bm.sty}{\usepackage{bm}}{}
\setmathfont{STIXTwoMath-Regular.otf}
\setmainfont{STIXTwoText-Regular.otf}[BoldFont=STIXTwoText-Bold.otf,ItalicFont=STIXTwoText-Italic.otf]
\setmathrm{STIXTwoText-Regular.otf}
\AtBeginDocument{\def\square{\mdlgwhtsquare}\def\bm#1{\symbf{#1}}}
% handwriting puts less space around = and + than print (p6.spacing: the person ~0.50 digit heights
% around =, TeX's default 5mu gave 0.70): relations 2.5mu, binary operators 2.5mu
\thickmuskip=2.5mu plus 2mu \medmuskip=2.5mu plus 1mu minus 1mu
% second-level scripts (e^{x^2}, \sqrt{1-\zeta^2} in an exponent): TeX sets them at 5.5 pt, too small
% to write by hand and read back (P8: the overshoot formula of the control-systems page)
\DeclareMathSizes{10}{10}{7}{6.3}
\usepackage{xeCJK}
\setCJKmainfont{FandolSong-Regular.otf}
"""

BODY_START = r"""\begin{document}
\newwrite\fnout\immediate\openout\fnout=\jobname.dims
\hoffset=-1in \voffset=-1in
\def\fnbox#1#2{\setbox0=\hbox{#2}\immediate\write\fnout{FNDIM #1 \the\wd0\space\the\ht0\space\the\dp0}%
\pdfpagewidth=\dimexpr\wd0+20pt\relax \pdfpageheight=\dimexpr\ht0+\dp0+20pt\relax
\shipout\vbox{\kern10pt\hbox{\kern10pt\box0}}}
"""

# operators whose limits go above and below (mathtext's overunder lists)
OVERUNDER = ("sum", "prod", "coprod", "bigcap", "bigcup", "bigsqcup", "bigvee", "bigwedge", "bigodot",
             "bigotimes", "bigoplus", "biguplus", "lim", "liminf", "limsup", "sup", "inf", "max", "min")
_OU = re.compile(r"\\(" + "|".join(OVERUNDER) + r")(?![A-Za-z])(?!\s*\\(?:no)?limits)")
_DROP = re.compile(r"\\(?:label|tag\*?)\s*\{[^{}]*\}|\\(?:nonumber|notag)(?![A-Za-z])")
MATRIX = re.compile(r"\\begin\{([pbvBV]?matrix\*?|smallmatrix)\}(.*?)\\end\{\1\}", re.S)

# pieces of assembled delimiters -> the delimiter
PIECE = {0x239B: 0x28, 0x239C: 0x28, 0x239D: 0x28, 0x239E: 0x29, 0x239F: 0x29, 0x23A0: 0x29,
         0x23A1: 0x5B, 0x23A2: 0x5B, 0x23A3: 0x5B, 0x23A4: 0x5D, 0x23A5: 0x5D, 0x23A6: 0x5D,
         0x23A7: 0x7B, 0x23A8: 0x7B, 0x23A9: 0x7B, 0x23AB: 0x7D, 0x23AC: 0x7D, 0x23AD: 0x7D,
         0x2320: 0x222B, 0x23AE: 0x222B, 0x2321: 0x222B, 0x23B7: 0x221A}
BRACE_EXT = 0x23AA            # shared by { and }
DELIMS = {0x28, 0x29, 0x5B, 0x5D, 0x7B, 0x7D, 0x7C, 0x2016, 0x2223, 0x2225, 0x27E8, 0x27E9, 0x2308, 0x2309,
          0x230A, 0x230B, 0x221A, 0x222B}


class TexError(Exception):
    pass


def _split_top(s, sep):
    """split at sep outside braces"""
    out, depth, cur, i = [], 0, "", 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            if s.startswith(sep, i) and depth == 0:
                out.append(cur)
                cur, i = "", i + len(sep)
                continue
            cur += s[i:i + 2]
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
        if depth == 0 and s.startswith(sep, i):
            out.append(cur)
            cur, i = "", i + len(sep)
            continue
        cur += s[i]
        i += 1
    out.append(cur)
    return out


def _tag_cells(m):
    env, body = m.group(1), m.group(2)
    if "\\begin{" in body:                                 # nested environment: leave untagged
        return m.group(0)
    rows = _split_top(body, "\\\\")
    out = []
    for r, row in enumerate(rows):
        cells = _split_top(row, "&")
        out.append("&".join(f"{{\\color[RGB]{{1,{r + 1},{c + 1}}}{cell}}}" if cell.strip() and r < 250 and c < 250
                            else cell for c, cell in enumerate(cells)))
    return f"\\begin{{{env}}}" + "\\\\".join(out) + f"\\end{{{env}}}"


_OPEN = [("\\{", "\\}"), ("\\|", "\\|"), ("\\langle", "\\rangle"), ("(", ")"), ("[", "]"), ("|", "|")]


def _grow_brackets(s):
    """"(\\begin{matrix} ... \\end{matrix})" (plain brackets round a matrix, as MathWriting labels and
    quick typing often have it): TeX keeps the brackets one line high, a hand draws them as tall as
    the matrix -> \\left( ... \\right)"""
    out, i = "", 0
    for m in re.finditer(r"\\begin\{(matrix|smallmatrix|array|aligned|gathered)\}", s):
        if m.start() < i:
            continue
        end = s.find("\\end{" + m.group(1) + "}", m.end())
        if end < 0:
            continue
        end += len("\\end{" + m.group(1) + "}")
        before, after = s[i:m.start()].rstrip(), s[end:]
        for o, c in _OPEN:
            if before.endswith(o) and after.lstrip().startswith(c) and not re.search(r"\\(left|big+l?|Big+l?)\s*\\?$", before[:-len(o)].rstrip() + "\\"):
                pre = before[:-len(o)]
                if re.search(r"\\(left|bigl?|Bigl?|biggl?|Biggl?)\s*$", pre):
                    break
                a2 = after.lstrip()[len(c):]
                out += pre + "\\left" + o + " " + s[m.start():end] + " \\right" + c
                i = len(s) - len(a2)
                break
        else:
            out += s[i:end]
            i = end
    return out + s[i:]


def prep(latex):
    """What is actually typeset for a formula."""
    s = _DROP.sub("", latex)
    s = _OU.sub(lambda m: m.group(0) + "\\limits", s)
    s = _grow_brackets(s)
    # a hand leaves a little room between the root's tick and what is under it (TeX sets them
    # touching; P7: roots read worse than with mathtext until this space)
    s = re.sub(r"\\sqrt\s*(\[[^\]]*\])?\s*\{", lambda m: "\\sqrt" + (m.group(1) or "") + "{\\mkern4mu ", s)
    s = MATRIX.sub(_tag_cells, s)
    s = re.sub(r"\\mathrm(?![A-Za-z])", r"\\symup", s)     # upright from the math font: has Greek (k\Omega)
    s = _space_digits(s)
    s = _outside(s, lambda t: re.sub(r"(?<![\\{])/", r"\\mkern2mu/\\mkern2mu ", t))   # room round a slash (a/b)
    s = _big_exponents(s)
    return s


def _big_exponents(s):
    r"""a long exponent with a root, fraction or slash in it (e^{-\pi\zeta/\sqrt{1-\zeta^2}}): at
    TeX's script size its inner parts are too small to write by hand and read; people write such an
    exponent larger. Set it at 8.5 pt (script size is 7)."""
    out, i = "", 0
    while True:
        j = s.find("^{", i)
        if j < 0:
            return out + s[i:]
        depth, m = 0, j + 1
        while m < len(s):
            if s[m] == "{" and s[m - 1] != "\\":
                depth += 1
            elif s[m] == "}" and s[m - 1] != "\\":
                depth -= 1
                if depth == 0:
                    break
            m += 1
        body = s[j + 2:m]
        complex_ = re.search(r"\\(sqrt|frac|dfrac|tfrac)|/", body) and len(re.sub(r"\\[a-zA-Z]+|[{}\s]", "x", body)) > 6
        if complex_ and m < len(s) and "\\text" not in body:
            out += s[i:j] + "^{\\text{\\fontsize{8.5}{9}\\selectfont$" + body + "$}}"
        else:
            out += s[i:m + 1]
        i = m + 1


def _root_room(s):
    r"""a root over something with a superscript (\sqrt{1-\zeta^2}): TeX's overbar clears the script
    by a hair, a hand's bar does not; give the bar room (an invisible \big| inside)"""
    out, i = "", 0
    while True:
        j = s.find("\\sqrt", i)
        if j < 0:
            return out + s[i:]
        k = j + 5
        if k < len(s) and s[k] == "[":
            k = s.find("]", k) + 1
        while k < len(s) and s[k] == " ":
            k += 1
        if k >= len(s) or s[k] != "{":
            out += s[i:k]
            i = k
            continue
        depth, m = 0, k
        while m < len(s):
            depth += {"{": 1, "}": -1}.get(s[m], 0) if s[m - 1] != "\\" else 0
            if depth == 0:
                break
            m += 1
        body = s[k + 1:m]
        if "^" in body:
            out += s[i:k + 1] + _root_room(body) + "\\vphantom{\\big|}}"
        else:
            out += s[i:m + 1]
        i = m + 1


DIGIT_MU = 2.0          # extra space between the digits of a number (p6.spacing: TeX 0.13, the person 0.33
                        # digit heights)
# left alone: chemistry, units, lengths, \text, \\[2pt], array column specs
_PROTECT = re.compile(r"\\(?:ce|SI|si|num|qty|unit|ang|hspace|vspace|kern|mkern|hskip|rule|text|begin)\s*"
                      r"(?:\[[^\]]*\])?(?:\{(?:[^{}]|\{[^{}]*\})*\})+|\\\\\s*\[[^\]]*\]")


def _outside(s, fn):
    """apply fn to the parts of s outside chemistry, units, lengths and \\text (_PROTECT)"""
    out, last = [], 0
    for m in _PROTECT.finditer(s):
        out.append(fn(s[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(fn(s[last:]))
    return "".join(out)


def _space_digits(s):
    """a little space between the digits of every number, outside chemistry, units and lengths"""
    out, last = [], 0
    for m in _PROTECT.finditer(s):
        out.append(_dd(s[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(_dd(s[last:]))
    return "".join(out)


def _dd(t):
    def one(m):
        if re.match(r"\s*(pt|mm|cm|em|ex|mu|in|bp|sp)\b", t[m.end():m.end() + 5]):
            return m.group(0)                             # a length, not a number
        return re.sub(r"(?<=\d)(?=\d)", f"\\\\mkern{DIGIT_MU:g}mu ", m.group(0))
    return re.sub(r"\d{2,}", one, t)


# math variants of plain marks: unicode-math sets ":" as the ratio sign, \mid as U+2223 ...
ALT = {0x2236: 0x3A, 0x2223: 0x7C, 0x2215: 0x2F, 0x2044: 0x2F, 0x2010: 0x2D, 0x2219: 0x22C5, 0x2758: 0x7C,
       0x2329: 0x27E8, 0x232A: 0x27E9, 0x3008: 0x27E8, 0x3009: 0x27E9, 0x2016: 0x2225}


def norm_cp(cp):
    """-> (cp, alt_cp, style) with math alphanumerics folded to plain letters"""
    if cp in ALT:
        return cp, ALT[cp], ""
    if 0x2100 <= cp <= 0x214F and cp != 0x210E:          # letterlike: script ℒ, fraktur ℜ, double-struck ℝ
        name = unicodedata.name(chr(cp), "")
        base = unicodedata.normalize("NFKC", chr(cp))
        if any(k in name for k in ("SCRIPT", "BLACK-LETTER", "DOUBLE-STRUCK")) and len(base) == 1 and base.isalpha():
            return cp, ord(base), ""
        return cp, None, ""
    if not (0x1D400 <= cp <= 0x1D7FF or cp == 0x210E):
        return cp, None, ""
    ch = chr(cp)
    name = unicodedata.name(ch, "")
    base = unicodedata.normalize("NFKC", ch)
    style = ("BoldItalic" if "BOLD ITALIC" in name else "Italic" if "ITALIC" in name or cp == 0x210E
             else "Bold" if "BOLD" in name else "")
    if len(base) != 1:
        return cp, None, style
    if any(k in name for k in ("DOUBLE-STRUCK", "SCRIPT", "FRAKTUR")):
        return cp, ord(base), style
    if name.endswith(" SYMBOL"):          # ϕ ϑ ϖ ϱ ϵ ϰ: NFKC would fold them into φ θ π ρ ε κ
        letter = name.split()[-2]
        for cand in (f"GREEK {letter} SYMBOL", f"GREEK LUNATE {letter} SYMBOL"):
            try:
                return ord(unicodedata.lookup(cand)), ord(base), style
            except KeyError:
                pass
    return ord(base), None, style


# ------------------------------------------------------------------ fonts

def texbin():
    from p1.paths import texbin as find
    d = find()
    if d:
        return d
    raise TexError("xelatex not found: install TeX Live / MacTeX, or set FN_TEXBIN to the directory with xelatex")


_FONTS = {}


def _font(name):
    if name not in _FONTS:
        from fontTools.ttLib import TTFont
        path = None
        for cand in (name + ".otf", name.lower() + ".otf", name + ".ttf", name.lower() + ".ttf"):
            r = subprocess.run([os.path.join(texbin(), "kpsewhich"), cand], capture_output=True, text=True)
            if r.stdout.strip():
                path = r.stdout.strip()
                break
        if path is None:
            _FONTS[name] = None
            return None
        f = TTFont(path, lazy=True)
        _FONTS[name] = {"gs": f.getGlyphSet(), "order": f.getGlyphOrder(), "upm": f["head"].unitsPerEm, "b": {}}
    return _FONTS[name]


def _glyph(name, gid):
    """(glyph name, ink bounds in font units or None)"""
    from fontTools.pens.boundsPen import BoundsPen
    f = _font(name)
    if f is None:
        return None, None
    if gid not in f["b"]:
        gname = f["order"][gid] if gid < len(f["order"]) else None
        b = None
        if gname is not None:
            pen = BoundsPen(f["gs"])
            f["gs"][gname].draw(pen)
            b = pen.bounds
        f["b"][gid] = (gname, b)
    return f["b"][gid]


# ------------------------------------------------------------------ reading one page

def _read_page(page, wd, ht, dp):
    """glyphs and rules of one shipped-out box, in em units, baseline at y = 0"""
    ox, oy = MARGIN, MARGIN + ht

    def u(x, y):
        return (x * BP2PT - ox) / PT, (y * BP2PT - oy) / PT
    glyphs = page_glyphs(page, u)
    glyphs = _merge_hpieces(_merge_pieces(glyphs))
    rules, vsegs = [], []
    return _page_rules(page, u, glyphs, rules, vsegs)


def page_glyphs(page, u):
    """every character drawn on a PDF page -> glyph dicts (code point, font, ink box via u, size in
    em); u maps PDF points (bp) to the caller's units"""
    glyphs = []
    for s in page.get_texttrace():
        fname = s["font"].split("+")[-1]
        size = s["size"] * BP2PT / PT                       # font size in em
        col = s.get("color") or (0, 0, 0)
        col = tuple(int(round(c * 255)) for c in col[:3]) if len(col) >= 3 else (0, 0, 0)
        cell = (col[1] - 1, col[2] - 1) if col[0] == 1 and col[1] >= 1 and col[2] >= 1 else None
        for ch in s["chars"]:
            cp0, gid, org = ch[0], ch[1], ch[2]
            f = _font(fname)
            if f is None:
                if len(ch) < 4 or ch[3][2] <= ch[3][0] or ch[3][3] <= ch[3][1]:
                    continue
                gname = None
                x0, y0 = u(ch[3][0], ch[3][1])
                x1, y1 = u(ch[3][2], ch[3][3])
            else:
                gname, b = _glyph(fname, gid)
                if b is None:                                    # a space
                    continue
                k = s["size"] / f["upm"]
                x0, y0 = u(org[0] + b[0] * k, org[1] - b[3] * k)
                x1, y1 = u(org[0] + b[2] * k, org[1] - b[1] * k)
            if cp0 in (0, 0xFFFD, 0xFFFF) and gname:          # no ToUnicode entry: from the glyph name
                from fontTools.agl import toUnicode
                u_ = toUnicode(gname.split(".")[0])
                if len(u_) == 1:
                    cp0 = ord(u_)
            cp, alt, style = norm_cp(cp0)
            font = fname
            if style:
                font = fname.split("-")[0] + "-" + style
            if cp in (0x2033, 0x2034):                       # f'' : the hand writes two (three) primes
                n = 2 if cp == 0x2033 else 3
                wk = (x1 - x0) / n
                for j in range(n):
                    glyphs.append({"cp": 0x2032, "font": fname, "box": [x0 + j * wk, y0, x0 + (j + 0.8) * wk, y1],
                                   "size": size, "gname": gname})
                continue
            g = {"cp": cp, "font": font, "box": [x0, y0, x1, y1], "size": size, "gname": gname}
            if alt:
                g["alt_cp"] = alt
            if cell:
                g["cell"] = cell
            if cp in DELIMS and gname and re.search(r"\.s\d+$", gname):
                g["font"] = "STIXSize-" + gname              # a size variant: stretch one sample to it
            if cp0 in PIECE or cp0 == BRACE_EXT or (gname and re.search(r"\.(t|x|b|m|ex|top|bot|mid)$", gname)):
                g["piece"] = PIECE.get(cp0, cp0)
            glyphs.append(g)
    return glyphs


def _page_rules(page, u, glyphs, rules, vsegs):
    for d in page.get_drawings():
        w = d.get("width") or 0.0
        for it in d["items"]:
            if it[0] == "l":
                (xa, ya), (xb, yb) = u(it[1].x, it[1].y), u(it[2].x, it[2].y)
                if abs(ya - yb) < 1e-3:                      # horizontal: bars and overlines
                    h = w * BP2PT / PT / 2
                    rules.append([min(xa, xb), ya - h, max(xa, xb), ya + h])
                elif abs(xa - xb) < 1e-3:                    # vertical: array column rules, one piece per row
                    vsegs.append([xa, min(ya, yb), max(ya, yb)])
            elif it[0] == "re":
                r = it[1]
                (xa, ya), (xb, yb) = u(r.x0, r.y0), u(r.x1, r.y1)
                if (yb - ya) < 0.15 and (xb - xa) > (yb - ya):
                    rules.append([xa, ya, xb, yb])
    # a column rule ({ccc|c}) is drawn row by row: join the pieces, write it as one long hand-drawn bar
    vsegs.sort()
    merged = []
    for x, y0, y1 in vsegs:
        if merged and abs(merged[-1][0] - x) < 0.05 and y0 <= merged[-1][2] + 0.1:
            merged[-1][2] = max(merged[-1][2], y1)
        else:
            merged.append([x, y0, y1])
    for x, y0, y1 in merged:
        glyphs.append({"cp": 0x7C, "font": "STIXSize-vrule", "box": [x - 0.03, y0, x + 0.03, y1], "size": 1.0,
                       "gname": "vrule", "stretch": True})
    return glyphs, rules


RHARP, LHARP = {0x21C0, 0x21C1}, {0x21BC, 0x21BD}
ARROWS = {0x2192, 0x2190, 0x27F6, 0x27F5, 0x21D2, 0x21D0, 0x2194, 0x21CC, 0x21CB} | RHARP | LHARP
HPIECE = {0x2212, 0x23AF, 0x2500, 0x3D} | ARROWS


def _merge_hpieces(glyphs):
    """extensible arrows (\\ce{->}, \\xrightarrow, \\longrightarrow) are set as overlapping minus
    signs plus an arrowhead: separate symbols never overlap, so overlapping ones are one arrow"""
    idx = sorted((i for i, g in enumerate(glyphs) if g["cp"] in HPIECE), key=lambda i: glyphs[i]["box"][0])
    groups, used = [], set()
    for i in idx:
        g = glyphs[i]
        for grp in groups:
            b = grp["box"]
            ymid = (g["box"][1] + g["box"][3]) / 2
            if g["box"][0] < b[2] - 0.02 and b[1] - 0.1 < ymid < b[3] + 0.1:
                grp["box"] = [min(b[0], g["box"][0]), min(b[1], g["box"][1]), max(b[2], g["box"][2]), max(b[3], g["box"][3])]
                grp["kids"].append(i)
                break
        else:
            groups.append({"box": list(g["box"]), "kids": [i]})
    out = []
    for grp in groups:
        if len(grp["kids"]) < 2:
            continue
        kids = [glyphs[i] for i in grp["kids"]]
        arrows = [k["cp"] for k in kids if k["cp"] in ARROWS]
        cp = arrows[0] if arrows else kids[0]["cp"]
        if set(arrows) & RHARP and set(arrows) & LHARP:          # \ce{<=>}: two harpoons, one sign
            cp = 0x21CC
        elif {0x2190, 0x27F5} & set(arrows) and {0x2192, 0x27F6} & set(arrows):   # \ce{<->}, \xleftrightarrow
            cp = 0x2194
        if cp == 0x27F6:
            cp = 0x2192
        out.append({"cp": cp, "font": "STIXSize-hassembled", "box": grp["box"], "size": kids[0]["size"],
                    "gname": "hassembled", "stretch": True})
        used |= set(grp["kids"])
    out = _pair_harpoons(out)
    return [g for i, g in enumerate(glyphs) if i not in used] + out


def _pair_harpoons(gs):
    r"""\ce{<=>}: a right harpoon over a left one is one equilibrium sign"""
    r = [g for g in gs if g["cp"] in RHARP]
    l_ = [g for g in gs if g["cp"] in LHARP]
    drop = set()
    for a in r:
        for b in l_:
            if id(b) in drop:
                continue
            ov = min(a["box"][2], b["box"][2]) - max(a["box"][0], b["box"][0])
            if ov > 0.5 * min(a["box"][2] - a["box"][0], b["box"][2] - b["box"][0]) and abs(a["box"][3] - b["box"][1]) < 0.5:
                a["cp"] = 0x21CC
                a["box"] = [min(a["box"][0], b["box"][0]), min(a["box"][1], b["box"][1]),
                            max(a["box"][2], b["box"][2]), max(a["box"][3], b["box"][3])]
                drop.add(id(b))
                break
    return [g for g in gs if id(g) not in drop]


def _merge_pieces(glyphs):
    """delimiters TeX built from several pieces -> one glyph"""
    pieces = [g for g in glyphs if "piece" in g]
    if not pieces:
        return glyphs
    rest = [g for g in glyphs if "piece" not in g]
    groups = [{"box": list(g["box"]), "kids": [g]} for g in pieces]

    def touch(a, b):
        ax0, ay0, ax1, ay1 = a["box"]
        bx0, by0, bx1, by1 = b["box"]
        ov = min(ax1, bx1) - max(ax0, bx0)
        return ov > 0.4 * min(ax1 - ax0, bx1 - bx0) and ay0 < by1 + 0.15 and ay1 > by0 - 0.15
    merged = True
    while merged:                                            # merge until no two groups touch
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if touch(groups[i], groups[j]):
                    a, b = groups[i], groups.pop(j)
                    a["box"] = [min(a["box"][0], b["box"][0]), min(a["box"][1], b["box"][1]),
                                max(a["box"][2], b["box"][2]), max(a["box"][3], b["box"][3])]
                    a["kids"] += b["kids"]
                    merged = True
                    break
            if merged:
                break
    out = rest
    for grp in groups:
        cps = [k["piece"] for k in grp["kids"] if k["piece"] != BRACE_EXT]
        base = max(set(cps), key=cps.count) if cps else 0x7B
        k0 = grp["kids"][0]
        out.append({"cp": base, "font": "STIXSize-assembled", "box": grp["box"], "size": k0["size"],
                    "gname": "assembled", **({"cell": k0["cell"]} if "cell" in k0 else {})})
    return out


# ------------------------------------------------------------------ compiling

class TexMath:
    def __init__(self, preamble_extra="", cache_path="data/p6/texmath_cache.pkl"):
        self.preamble_extra = preamble_extra
        self.cache_path = cache_path
        self.mem = {}
        self.dirty = False
        if cache_path and os.path.exists(cache_path):
            try:
                self.mem = pickle.load(open(cache_path, "rb"))
            except Exception:
                self.mem = {}

    def key(self, latex):
        return hashlib.sha1((f"v{VERSION}\0" + PREAMBLE + self.preamble_extra + "\0" + latex).encode()).hexdigest()

    def save(self):
        if self.cache_path and self.dirty:
            os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
            tmp = self.cache_path + f".tmp{os.getpid()}"
            pickle.dump(self.mem, open(tmp, "wb"))
            os.replace(tmp, self.cache_path)
            self.dirty = False

    def _compile(self, latexes):
        """-> {latex: entry}; entry = {"glyphs", "rules", "wd", "ht", "dp", "warn"} or {"error": msg}"""
        import pymupdf
        out = {}
        with tempfile.TemporaryDirectory(prefix="fn_tex") as d:
            body = []
            for i, s in enumerate(latexes):
                body.append(f"\\typeout{{FNBEGIN {i}}}\n\\fnbox{{{i}}}{{${prep(s)}$}}\n\\typeout{{FNEND {i}}}")
            src = PREAMBLE + self.preamble_extra + "\n" + BODY_START + "\n".join(body) + "\n\\end{document}\n"
            open(os.path.join(d, "f.tex"), "w", encoding="utf-8").write(src)
            r = subprocess.run([os.path.join(texbin(), "xelatex"), "-interaction=nonstopmode", "f.tex"],
                               cwd=d, capture_output=True, text=True, errors="replace", timeout=600)
            log = open(os.path.join(d, "f.log"), encoding="utf-8", errors="replace").read() \
                if os.path.exists(os.path.join(d, "f.log")) else r.stdout
            # errors and missing characters per formula
            errs, warns, cur = {}, {}, None
            lines = log.split("\n")
            for j, ln in enumerate(lines):
                m = re.match(r"FNBEGIN (\d+)", ln)
                if m:
                    cur = int(m.group(1))
                    continue
                if re.match(r"FNEND \d+", ln):
                    cur = None
                    continue
                if ln.startswith("! "):
                    msg = ln[2:] + " " + " ".join(x.strip() for x in lines[j + 1:j + 3])
                    errs.setdefault(cur, msg)
                elif "Missing character" in ln:
                    warns.setdefault(cur, []).append(ln.strip())
            dims = []
            dp_file = os.path.join(d, "f.dims")
            if os.path.exists(dp_file):
                for ln in open(dp_file, encoding="utf-8", errors="replace"):
                    m = re.match(r"FNDIM (\d+) (-?[\d.]+)pt\s*(-?[\d.]+)pt\s*(-?[\d.]+)pt", ln)
                    if m:
                        dims.append((int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
            pdf = os.path.join(d, "f.pdf")
            if None not in errs and len(dims) == len(latexes) and os.path.exists(pdf):
                with pymupdf.open(pdf) as doc:
                    if doc.page_count == len(dims):
                        for pg, (i, wd, ht, dp) in enumerate(dims):
                            s = latexes[i]
                            if i in errs:
                                out[s] = {"error": errs[i]}
                                continue
                            g, rl = _read_page(doc[pg], wd, ht, dp)
                            out[s] = {"glyphs": g, "rules": rl, "wd": wd / PT, "ht": ht / PT, "dp": dp / PT,
                                      "warn": warns.get(i, [])}
                        return out

        if len(latexes) == 1:
            return {latexes[0]: {"error": errs.get(None) or errs.get(0) or "TeX run failed"}}
        for s in latexes:
            out.update(self._compile([s]))
        return out

    def prefetch(self, latexes):
        todo = sorted({s for s in latexes if s.strip() and self.key(s) not in self.mem})
        if not todo:
            return
        res = self._compile(todo)
        for s, e in res.items():
            self.mem[self.key(s)] = e
        self.dirty = True
        self.save()

    def entry(self, latex):
        k = self.key(latex)
        if k not in self.mem:
            self.prefetch([latex])
        return self.mem[k]

    def layout(self, latex, em=PT):
        if not latex.strip():
            return [], []
        e = self.entry(latex)
        if "error" in e:
            raise TexError(f"{latex}: {e['error']}")
        glyphs = []
        for g in e["glyphs"]:
            h = dict(g)
            h["box"] = [v * em for v in g["box"]]
            glyphs.append(h)
        rules = [[v * em for v in r] for r in e["rules"]]
        return glyphs, rules


_DEFAULT = None


def default():
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = TexMath()
    return _DEFAULT


def set_preamble(extra):
    """User macros (\\newcommand ...) and packages from the document; a new engine, same cache file."""
    global _DEFAULT
    if _DEFAULT is None or _DEFAULT.preamble_extra != extra:
        _DEFAULT = TexMath(extra)


def layout(latex, em=PT):
    return default().layout(latex, em)


def prefetch(latexes):
    default().prefetch(latexes)


def main():
    t = TexMath(cache_path=None)
    import time
    t0 = time.time()
    t.prefetch(sys.argv[1:])
    print(f"compiled {len(sys.argv) - 1} in {time.time() - t0:.1f}s")
    for s in sys.argv[1:]:
        e = t.entry(s)
        if "error" in e:
            print(s, "ERROR", e["error"])
            continue
        print(s, f"wd {e['wd']:.2f} ht {e['ht']:.2f} dp {e['dp']:.2f}", "warn" if e["warn"] else "")
        for g in e["glyphs"]:
            print("  ", hex(g["cp"]), chr(g["cp"]), g["font"], g.get("cell", ""), [round(v, 2) for v in g["box"]])
        for r in e["rules"]:
            print("   rule", [round(v, 2) for v in r])


if __name__ == "__main__":
    main()
