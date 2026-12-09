"""P6a: Markdown (the main input) or .tex -> the blocks the page writer (p3.write) understands,
through pandoc, so both formats give the same structure:

  ("h", level, text)        heading
  ("p", text)               paragraph; inline formulas as $...$
  ("li", marker, text, lvl) list item: "·" for bullets, "1." / "(a)" ... for numbered, lvl = nesting
  ("math", latex)           displayed formula (align / gather / equation ... are kept as written;
                            display_rows() splits them into the rows a hand writes one under another)
  ("table", rows)           first row = header; cells may hold $...$
  ("code", text)            code or pseudocode, written line by line with its indentation
  ("gap", em)               a little extra space ("---")
  ("raw", tex)              LaTeX the writer cannot write yet (tikz pictures ...): reported, skipped (P8)

Markdown dialect: pandoc's, with $...$, $$...$$, \\(...\\), \\[...\\], LaTeX math environments
written directly (\\begin{align} ...), \\newcommand macros (expanded by pandoc), YAML front matter
(title; header-includes with \\usepackage lines, passed on to the formula typesetter).

  python -m p6.doc file.md|file.tex       # print the blocks
"""
import json
import os
import re
import shutil
import subprocess
import sys

MD_FORMAT = "markdown+tex_math_single_backslash+east_asian_line_breaks"
MATH_ENVS = ("equation", "align", "gather", "multline", "eqnarray", "flalign", "alignat", "split",
             "aligned", "gathered", "displaymath", "math")
# full-width marks people write the same as the ASCII ones (as p3.write.FULL2HALF), and pandoc's
# smart quotes back to the plain marks the writer draws
FULL2HALF = {"（": "(", "）": ")", "；": ";", "！": "!", "？": "?", "％": "%", "＝": "=", "＋": "+", "－": "-",
             "“": "\"", "”": "\"", "‘": "'", "’": "'", "²": "^2", "　": " ",
             "—": "-", "–": "-", "−": "-", "…": "...", "\u00a0": " ", "\u2009": " ", "\u202f": " "}
FIG_CLASSES = {"tikz", "circuitikz", "chemfig", "tikzcd", "pgfplots"}
FIG_ENV = re.compile(r"\s*(\\begin\{(tikzpicture|circuitikz|tikzcd|axis)\}|\\chemfig\b|\\schemestart\b)")
_MATH_ENV = re.compile(r"^\s*\\begin\{(" + "|".join(MATH_ENVS) + r")(\*?)\}")
_BEGIN_MATH_ENV = re.compile(r"\\begin\{(" + "|".join(MATH_ENVS) + r")(\*?)\}")
_UNICODE_MATH = {
    "×": r"\times",
    "÷": r"\div",
    "≤": r"\le",
    "≥": r"\ge",
    "≠": r"\ne",
    "≈": r"\approx",
    "±": r"\pm",
    "∞": r"\infty",
    "→": r"\to",
    "⇒": r"\Rightarrow",
    "∈": r"\in",
    "∀": r"\forall",
    "∃": r"\exists",
    "∑": r"\sum",
    "∫": r"\int",
    "√": r"\surd",
    "π": r"\pi",
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "λ": r"\lambda",
    "μ": r"\mu",
    "σ": r"\sigma",
    "θ": r"\theta",
    "Δ": r"\Delta",
    "Ω": r"\Omega",
}


def _strip_outer_md_fence(text):
    """Strip an outer ```markdown ... ``` or ```md ... ``` fence if it wraps the entire input."""
    lines = text.splitlines()
    first = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    if first is None:
        return text
    last = next((i for i in range(len(lines) - 1, -1, -1) if lines[i].strip()), None)
    m_open = re.match(r"^[ \t]*(`{3,})[ \t]*(?:markdown|md)[ \t]*$", lines[first], re.IGNORECASE)
    if not m_open or last is None or last <= first:
        return text
    fence_len = len(m_open.group(1))
    m_close = re.match(r"^[ \t]*(`{3,})[ \t]*$", lines[last])
    if not m_close or len(m_close.group(1)) < fence_len:
        return text
    depth = 1
    for ln in lines[first + 1:last]:
        m_f = re.match(r"^[ \t]*(`{3,})(.*)$", ln)
        if not m_f:
            continue
        fl, rest = len(m_f.group(1)), m_f.group(2).strip()
        if not rest:
            if depth > 1 and (fence_len == 3 or fl < fence_len):
                depth -= 1
            elif fl >= fence_len:
                return text
        elif fence_len == 3 or fl < fence_len:
            depth += 1
    if depth != 1:
        return text
    inner = "\n".join(lines[first + 1:last])
    return inner + ("\n" if text.endswith("\n") else "")


def _normalize_display_brackets(text):
    """Dedent indented/spaced \\[...\\] display blocks outside fenced code so pandoc parses math."""
    lines = text.splitlines()
    out = []
    i, n = 0, len(lines)
    fence_char, fence_len = None, 0
    while i < n:
        ln = lines[i]
        if fence_char is not None:
            out.append(ln)
            m_end = re.match(rf"^[ \t]*({re.escape(fence_char)}{{{fence_len},}})[ \t]*$", ln)
            if m_end:
                fence_char, fence_len = None, 0
            i += 1
            continue
        m_fence = re.match(r"^[ \t]*(`{3,}|~{3,})(.*)$", ln)
        if m_fence:
            fence_char, fence_len = m_fence.group(1)[0], len(m_fence.group(1))
            out.append(ln)
            i += 1
            continue
        m_open = re.match(r"^[ \t]*\\\[(.*)$", ln)
        if m_open:
            if re.search(r"(?<!\\)(?:\\\\)*\\\]", m_open.group(1)):
                if re.match(r"^[ \t]*\\\[.*(?<!\\)(?:\\\\)*\\\][ \t]*$", ln):
                    out.append(ln.strip(" \t"))
                else:
                    out.append(ln.lstrip(" \t"))
                i += 1
                continue
            j = i + 1
            found = -1
            while j < n:
                if re.match(r"^[ \t]*(`{3,}|~{3,})", lines[j]):
                    break
                if re.search(r"(?<!\\)(?:\\\\)*\\\]", lines[j]):
                    found = j
                    break
                j += 1
            if found != -1:
                block = lines[i:found + 1]
                out.append(block[0].strip(" \t") if block[0].strip(" \t") == r"\[" else block[0].lstrip(" \t").rstrip(" \t"))
                inner = [b for b in block[1:-1] if b.strip()]
                if inner:
                    indents = [len(b) - len(b.lstrip(" \t")) for b in inner]
                    cut = min(indents)
                    for b in inner:
                        out.append(b[cut:].rstrip(" \t"))
                end_ln = block[-1].strip(" \t") if block[-1].strip(" \t") == r"\]" else block[-1].lstrip(" \t").rstrip(" \t")
                out.append(end_ln)
                i = found + 1
                continue
        out.append(ln)
        i += 1
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def _find_unescaped(text, token, start, stop_on_blank=False):
    i, n = start, len(text)
    while i < n:
        if stop_on_blank and text[i] == "\n":
            m_blank = re.match(r"\n[ \t]*\n", text[i:])
            if m_blank:
                return -1
        if text.startswith(token, i):
            return i
        if text[i] == "\\":
            i += 2
            continue
        i += 1
    return -1


def _unicode_math_to_latex(text):
    """Convert stray Unicode math symbols outside code and math spans to inline LaTeX math."""
    out = []
    i, n = 0, len(text)
    while i < n:
        if i == 0 or text[i - 1] == "\n":
            m_fence = re.match(r"[ \t]*(`{3,}|~{3,})[^\n]*", text[i:])
            if m_fence:
                fstr = m_fence.group(1)
                fch, flen = fstr[0], len(fstr)
                pos = i + m_fence.end()
                m_close = re.search(rf"\n[ \t]*{re.escape(fch)}{{{flen},}}[ \t]*(?=\n|$)", text[pos:])
                end = pos + m_close.end() if m_close else n
                out.append(text[i:end])
                i = end
                continue
        if text[i] == "`":
            m_ticks = re.match(r"`+", text[i:])
            ticks = m_ticks.group(0)
            tlen = len(ticks)
            j = i + tlen
            end = -1
            while j < n:
                if text[j] == "\n" and re.match(r"\n[ \t]*\n", text[j:]):
                    break
                if text[j] == "`":
                    m_end = re.match(r"`+", text[j:])
                    if len(m_end.group(0)) == tlen:
                        end = j + tlen
                        break
                    j += len(m_end.group(0))
                    continue
                j += 1
            if end != -1:
                out.append(text[i:end])
                i = end
            else:
                out.append(ticks)
                i += tlen
            continue
        if text[i] == "\\":
            if text.startswith(r"\(", i):
                k = _find_unescaped(text, r"\)", i + 2)
                if k != -1:
                    out.append(text[i:k + 2])
                    i = k + 2
                    continue
            elif text.startswith(r"\[", i):
                k = _find_unescaped(text, r"\]", i + 2)
                if k != -1:
                    out.append(text[i:k + 2])
                    i = k + 2
                    continue
            elif (m_env := _BEGIN_MATH_ENV.match(text, i)):
                end_tok = f"\\end{{{m_env.group(1)}{m_env.group(2)}}}"
                k = text.find(end_tok, m_env.end())
                if k != -1:
                    out.append(text[i:k + len(end_tok)])
                    i = k + len(end_tok)
                    continue
            out.append(text[i:i + 2])
            i += 2
            continue
        if text[i] == "$":
            if text.startswith("$$", i):
                k = _find_unescaped(text, "$$", i + 2)
                if k != -1:
                    out.append(text[i:k + 2])
                    i = k + 2
                    continue
                out.append("$$")
                i += 2
                continue
            if i + 1 < n and not text[i + 1].isspace():
                j = i + 1
                end = -1
                while j < n:
                    if text[j] == "\n" and re.match(r"\n[ \t]*\n", text[j:]):
                        break
                    if text[j] == "\\":
                        j += 2
                        continue
                    if text[j] == "$":
                        if not text[j - 1].isspace() and not text.startswith("$$", j):
                            end = j + 1
                            break
                        break
                    j += 1
                if end != -1:
                    out.append(text[i:end])
                    i = end
                    continue
            out.append("$")
            i += 1
            continue
        cmd = _UNICODE_MATH.get(text[i])
        if cmd is not None:
            trail = " " if (i + 1 < n and text[i + 1].isdigit()) else ""
            out.append(f"${cmd}${trail}")
            i += 1
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def preprocess_markdown(text):
    """Normalize LLM/markdown quirks (outer md fences, indented \\[...\\], stray Unicode math)."""
    text = _strip_outer_md_fence(text)
    text = _normalize_display_brackets(text)
    return _unicode_math_to_latex(text)


def pandoc_bin():
    for p in (os.environ.get("FN_PANDOC"), shutil.which("pandoc")):
        if p and os.path.exists(p):
            return p
    try:
        import pypandoc
        return pypandoc.get_pandoc_path()
    except Exception:
        raise RuntimeError("pandoc not found (pip install pypandoc_binary, or set FN_PANDOC)")


def to_ast(text, fmt):
    r = subprocess.run([pandoc_bin(), "-f", fmt, "-t", "json"], input=text, capture_output=True, encoding="utf-8")
    if r.returncode:
        raise RuntimeError("pandoc: " + r.stderr.strip())
    return json.loads(r.stdout)


# ------------------------------------------------------------------ inlines

def inl(xs, out=None):
    """inline list -> text with $math$; displayed math inside a paragraph splits it ("\0D" marks)"""
    s = []
    for x in xs:
        t, c = x["t"], x.get("c")
        if t == "Str":
            t_ = _plain("".join(FULL2HALF.get(ch, ch) for ch in c)).replace("$", "＄")
            s.append(re.sub("[◻□∎■▪]", lambda _: "$\\square$", t_))          # end of proof (pandoc's \qed)
        elif t in ("Space", "SoftBreak", "LineBreak"):
            s.append(" ")
        elif t in ("Emph", "Strong", "Underline", "Strikeout", "Superscript", "Subscript", "SmallCaps"):
            s.append(inl(c))
        elif t == "Span":
            s.append(inl(c[1]))
        elif t == "Link":
            s.append(inl(c[1]))
        elif t == "Quoted":
            q = ('"', '"') if c[0]["t"] == "DoubleQuote" else ("'", "'")
            s.append(q[0] + inl(c[1]) + q[1])
        elif t == "Cite":
            s.append(inl(c[1]))
        elif t == "Code":
            s.append(c[1])
        elif t == "Math":
            if c[0]["t"] == "DisplayMath":
                s.append("\0D" + c[1] + "\0E")
            else:
                s.append("$" + c[1].strip() + "$")
        elif t == "RawInline":
            fmt, raw = c
            if fmt in ("tex", "latex") and _MATH_ENV.match(raw):
                s.append("\0D" + raw + "\0E")
            elif fmt in ("tex", "latex"):
                m = re.fullmatch(r"\\(?:text|textbf|textit|emph|mbox)\{([^{}]*)\}", raw.strip())
                if m:
                    s.append(m.group(1))
                elif raw.strip() in ("\\qquad", "\\quad", "\\,", "\\ ", "~"):
                    s.append(" ")
                elif raw.strip() in ("\\qed", "\\blacksquare", "\\square"):
                    s.append("$\\square$")
        # Image, Note (footnotes): not written
    return "".join(s)


def _plain(t):
    """accented Latin letters (Ampère, naïve) -> the plain letter: the pools have no accents yet"""
    import unicodedata
    if t.isascii():
        return t
    out = []
    for ch in t:
        if "LATIN" in unicodedata.name(ch, ""):
            from p2.page import accent_split
            if not accent_split(ch)[1]:               # accents the writer draws stay (p2.page.add_accent)
                ch = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
        out.append(ch)
    return "".join(out)


def split_display(text):
    """paragraph text with \0D...\0E -> [("p", text) | ("math", latex)]"""
    out = []
    for k, part in enumerate(re.split(r"\0D|\0E", text)):
        if k % 2:
            out.append(("math", part.strip()))
        elif part.strip():
            out.append(("p", re.sub(r"\s+", " ", part).strip()))
    return out


# ------------------------------------------------------------------ blocks

def _marker(attrs, n):
    start, style, delim = attrs
    k = start + n
    st, dl = style["t"], delim["t"]
    if st == "LowerAlpha":
        v = chr(ord("a") + (k - 1) % 26)
    elif st == "UpperAlpha":
        v = chr(ord("A") + (k - 1) % 26)
    elif st in ("LowerRoman", "UpperRoman"):
        v = _roman(k)
        v = v.lower() if st == "LowerRoman" else v
    else:
        v = str(k)
    if dl == "TwoParens":
        return f"({v})"
    if dl == "OneParen":
        return f"{v})"
    if st in ("LowerAlpha", "UpperAlpha") and dl == "DefaultDelim":
        return f"({v})"
    return f"{v}."


def _roman(n):
    out = ""
    for v, s in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"),
                 (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v:
            out, n = out + s, n - v
    return out


def _cell(blocks):
    return " ".join(inl(b["c"]) for b in blocks if b["t"] in ("Para", "Plain")).replace("\0D", "$").replace("\0E", "$")


def _expand_section(raw_rows, ncols):
    grid = []
    for r_idx, r in enumerate(raw_rows):
        while len(grid) <= r_idx:
            grid.append([None] * ncols)
        col = 0
        for cell in r[1]:
            while col < len(grid[r_idx]) and grid[r_idx][col] is not None:
                col += 1
            rs = min(max(1, int(cell[2])), len(raw_rows) - r_idx)
            cs = max(1, int(cell[3]))
            txt = _cell(cell[4])
            for dr in range(rs):
                rr = r_idx + dr
                while len(grid) <= rr:
                    grid.append([None] * ncols)
                need = col + cs
                if len(grid[rr]) < need:
                    grid[rr].extend([None] * (need - len(grid[rr])))
                for dc in range(cs):
                    cc = col + dc
                    if grid[rr][cc] is None:
                        grid[rr][cc] = txt if (dr == 0 and dc == 0) else ""
            col += cs
    return [["" if v is None else v for v in row] for row in grid]


def _table(c):
    ncols = len(c[2])
    head, bodies = c[3], c[4]
    rows = _expand_section(head[1], ncols)
    for b in bodies:
        rows.extend(_expand_section(b[2] + b[3], ncols))
    if not rows:
        return rows
    width = max(ncols, max(len(r) for r in rows))
    return [r + [""] * (width - len(r)) for r in rows]


def blocks_of(bs, lvl=0, warn=None):
    out = []
    for b in bs:
        t, c = b["t"], b.get("c")
        if t == "Header":
            out.append(("h", c[0], inl(c[2]).replace("\0D", "$").replace("\0E", "$")))
        elif t in ("Para", "Plain"):
            raws = [x for x in c if x["t"] not in ("Space", "SoftBreak", "LineBreak")]
            if len(raws) == 1 and raws[0]["t"] == "RawInline" and FIG_ENV.match(raws[0]["c"][1]):
                out.append(("figure", raws[0]["c"][1]))     # a \chemfig{...} on its own line
                continue
            for x in raws:
                if x["t"] == "Image":                        # a picture: not drawn, its caption noted (P8)
                    out.append(("image", x["c"][2][0], inl(x["c"][1])))
            text = inl(c)
            if text.strip():
                out += split_display(text)
        elif t in ("BulletList", "OrderedList"):
            items = c if t == "BulletList" else c[1]
            for n, item in enumerate(items):
                mark = "·" if t == "BulletList" else _marker(c[0], n)
                sub = blocks_of(item, lvl + 1, warn)
                first = next((k for k, x in enumerate(sub) if x[0] == "p"), None)
                if first is None:
                    out.append(("li", mark, "", lvl))
                    out += sub
                else:
                    out += sub[:first] + [("li", mark, sub[first][1], lvl)] + sub[first + 1:]
        elif t == "CodeBlock":
            classes = c[0][1]
            if set(classes) & FIG_CLASSES or FIG_ENV.match(c[1]):
                out.append(("figure", c[1]))           # ```tikz / ```circuitikz / ```chemfig: drawn by hand (P8)
            else:
                out.append(("code", c[1]))
        elif t == "Table":
            out.append(("table", _table(c)))
        elif t == "HorizontalRule":
            out.append(("gap", 0.8))
        elif t in ("BlockQuote",):
            out += blocks_of(c, lvl, warn)
        elif t == "Div":
            out += blocks_of(c[1], lvl, warn)
        elif t == "Figure":
            sub = blocks_of(c[2], lvl, warn)
            cap = " ".join(inl(b["c"]) for b in c[1][1] if b["t"] in ("Plain", "Para")) if c[1] and c[1][1] else ""
            out += [(x[0], x[1], x[2] or cap) if x[0] == "image" else x for x in sub]
        elif t == "LineBlock":
            for ln in c:
                out.append(("p", inl(ln)))
        elif t == "RawBlock":
            fmt, raw = c
            if fmt in ("tex", "latex") and _MATH_ENV.match(raw):
                out.append(("math", raw.strip()))
            elif fmt in ("tex", "latex") and FIG_ENV.match(raw):
                out.append(("figure", raw.strip()))
            elif fmt in ("tex", "latex") and re.match(r"\s*\\(newcommand|renewcommand|def|DeclareMathOperator|usepackage)", raw):
                pass                                          # macros: already expanded by pandoc
            else:
                out.append(("raw", raw))
                if warn is not None:
                    warn.append(f"not written yet: {raw[:60]!r}")
        elif t == "DefinitionList":
            for term, defs in c:
                out.append(("p", inl(term)))
                for d in defs:
                    out += blocks_of(d, lvl + 1, warn)
    return out


def usepackages(meta):
    """\\usepackage lines from the YAML header-includes, for the formula typesetter"""
    hi = meta.get("header-includes")
    if not hi:
        return ""
    raws = []

    def walk(x):
        if isinstance(x, dict):
            if x.get("t") == "RawBlock" or x.get("t") == "RawInline":
                raws.append(x["c"][1])
            else:
                walk(x.get("c"))
        elif isinstance(x, list):
            for y in x:
                walk(y)
    walk(hi)
    keep = []
    for r in raws:
        for ln in r.split("\n"):
            if re.match(r"\s*\\(usepackage|DeclareMathOperator|newcommand|renewcommand)", ln):
                keep.append(ln.strip())
    return "\n".join(keep)


def parse(text, fmt="markdown"):
    """-> (blocks, preamble_extra, warnings)"""
    warn = []
    if fmt == "markdown":
        text = preprocess_markdown(text)
    ast = to_ast(text, MD_FORMAT if fmt == "markdown" else "latex")
    blocks = []
    title = ast["meta"].get("title")
    if title:
        blocks.append(("h", 1, inl(title["c"]) if title["t"] == "MetaInlines" else
                       " ".join(inl(b["c"]) for b in title["c"])))
    blocks += blocks_of(ast["blocks"], 0, warn)
    pre = usepackages(ast["meta"]) if fmt == "markdown" else "\n".join(
        ln for ln in text.split("\\begin{document}")[0].split("\n") if re.match(r"\s*\\usepackage", ln))
    return blocks, math_packages(pre), warn


# packages that add math notation and work with unicode-math (the formula typesetter already loads
# amsmath, mathtools, xcolor, mhchem, siunitx, physics); anything else in a preamble (amssymb,
# fonts, page layout, hyperref ...) is left out: it is not needed for formulas and may clash
MATH_PACKAGES = {"mathrsfs", "bm", "cancel", "esint", "braket", "tensor", "upgreek", "xfrac", "nicefrac",
                 "units", "chemformula", "bbm", "dsfont", "stmaryrd", "cases", "empheq", "derivative",
                 "diffcoeff", "steinmetz", "circledsteps", "centernot", "accents", "mathdots", "esvect"}


def math_packages(pre):
    out = []
    for m in re.finditer(r"\\usepackage(\[[^\]]*\])?\{([^}]*)\}", pre):
        keep = [p.strip() for p in m.group(2).split(",") if p.strip() in MATH_PACKAGES]
        if keep:
            out.append(f"\\usepackage{m.group(1) or ''}{{{','.join(keep)}}}")
    for ln in pre.split("\n"):
        if re.match(r"\s*\\(DeclareMathOperator|newcommand|renewcommand)", ln):
            out.append(ln.strip())
    return "\n".join(out)


def parse_file(path):
    fmt = "latex" if path.endswith(".tex") else "markdown"
    return parse(open(path, encoding="utf-8").read(), fmt)


# ------------------------------------------------------------------ displayed formulas

def _split_top(s, sep):
    """Split display rows or cells outside brace groups and nested environments."""
    parts = []
    start = braces = environments = 0
    for m in re.finditer(r"\\(?:(begin|end)\s*\{[^{}]+\}|.)|[{}&]", s, re.S):
        token = m.group()
        if token == "{":
            braces += 1
        elif token == "}":
            braces -= 1
        elif m.group(1) and braces == 0:
            environments += 1 if m.group(1) == "begin" else -1
        elif token == sep and braces == environments == 0:
            parts.append(s[start:m.start()])
            start = m.end()
    parts.append(s[start:])
    return parts


def display_rows(latex):
    """A displayed formula -> rows as a hand writes them: [(left, right)]; right holds the
    relation onwards. Multi-line environments give one row per line (align: split at the first &,
    so continuation lines "&= ..." line up under the first relation); everything else is one row
    (None, latex)."""
    s = latex.strip()
    m = re.match(r"\\begin\{(\w+)(\*?)\}(.*)\\end\{\1\2\}\s*$", s, re.S)
    env = m.group(1) if m else None
    if env in ("equation", "displaymath", "math"):
        s, env = m.group(3).strip(), None
        m2 = re.match(r"\\begin\{(split|aligned|gathered)\}(.*)\\end\{\1\}\s*$", s, re.S)
        if m2:
            env, body = m2.group(1), m2.group(2)
        else:
            return [(None, s)]
    elif env in ("align", "flalign", "alignat", "eqnarray", "gather", "multline", "split", "aligned", "gathered"):
        body = m.group(3)
        if env == "alignat":
            body = re.sub(r"^\s*\{\d+\}", "", body)
    else:
        m2 = re.match(r"\\begin\{(aligned|gathered|split)\}(.*)\\end\{\1\}\s*$", s, re.S)
        if not m2:
            return [(None, s)]
        env, body = m2.group(1), m2.group(2)
    if env in ("aligned", "gathered"):
        body = re.sub(r"^\s*\[\s*[tcb]?\s*\]", "", body)
    rows = _split_top(body, "\\\\")
    # AMS row breaks look for the option immediately after \\ or \\*; eqnarray skips spaces.
    space = r"\s*" if env == "eqnarray" else ""
    row_option = rf"^{space}\*?{space}(?:\[[^\]]*\])?"
    rows[1:] = [re.sub(row_option, "", r) for r in rows[1:]]
    rows = [r.strip() for r in rows if r.strip()]
    out = []
    for r in rows:
        if env in ("gather", "gathered", "multline"):
            out.append((None, r))
            continue
        cells = _split_top(r, "&")
        if env == "eqnarray":
            out.append((cells[0].strip(), " ".join(c.strip() for c in cells[1:])))
        elif len(cells) == 1:
            out.append((None, cells[0].strip()))
        else:
            out.append((cells[0].strip(), " \\quad ".join(c.strip() for c in cells[1:] if c.strip())))
    return out or [(None, s)]


def main():
    blocks, pre, warn = parse_file(sys.argv[1])
    for b in blocks:
        print(b)
        if b[0] == "math":
            print("    rows:", display_rows(b[1]))
    print("preamble:", repr(pre))
    for w in warn:
        print("warning:", w)


if __name__ == "__main__":
    main()
