<h1 align="center">Holograph</h1>

<p align="center"><b>Does your handwritten homework for you.</b><br>
Give it the solution in Markdown / LaTeX. A neural network writes it out stroke by stroke,<br>
text, formulas and TikZ figures included, as an iPad-style PDF or a photo of paper. Not a font with noise.</p>

<p align="center">
<a href="LICENSE"><img alt="code: MIT" src="https://img.shields.io/badge/code-MIT-1f6feb"></a>
<a href="DATA_LICENSE.md"><img alt="data: CC BY-NC-SA 4.0" src="https://img.shields.io/badge/preset%20data-CC%20BY--NC--SA%204.0-8250df"></a>
<img alt="python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab">
<a href="https://github.com/Feynman724/holograph/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/Feynman724/holograph?style=social"></a>
<a href="https://blog.oppenheimer123.xyz/projects/holograph/"><img alt="project page" src="https://img.shields.io/badge/project%20page-live%20demo-2da44e"></a>
</p>

<p align="center"><a href="https://blog.oppenheimer123.xyz/projects/holograph/#film"><img src="docs/assets/film.jpg" width="760" alt="Watch: the pipeline in 37 seconds (video on the project page)"></a><br>
<sub>▶ <a href="https://blog.oppenheimer123.xyz/projects/holograph/#film">Watch the 37-second video</a> · <a href="https://blog.oppenheimer123.xyz/projects/holograph/media/film/holograph.mp4">MP4</a></sub></p>

<p align="center"><img src="docs/assets/writing.gif" width="760" alt="One solution written out stroke by stroke in three of the preset hands"></p>
<p align="center"><img src="docs/assets/figure.gif" width="560" alt="A force diagram written in TikZ, drawn stroke by stroke"></p>

[中文说明](#中文说明) · [Project page with live demos](https://blog.oppenheimer123.xyz/projects/holograph/)

> **Fork / Extended Edition**: Based on [Feynman724/holograph](https://github.com/Feynman724/holograph) (MIT Licence, © 2026 Feynman Sun).  
> Additional features in this fork:
> - **University paper templates & lighting**: `university_hw` (`hw`), `uni_lab_grid` (`lab_grid`), `exam_paper` (`exam`), `looseleaf_b5` (`looseleaf`), plus `classroom` and `warm_desk` photo lighting.
> - **Strikeout styles & messy presets**: `--strike-style auto|single|double|scribble` and named `--messy` presets (`exam`, `normal`, `rushed`, `deadline`).
> - **Parser, math & figure upgrades**: AI Markdown cleanup (`preprocess_markdown`), merged-cell tables (`colspan`/`rowspan`), `\cancel{}` & `\bm{}` support, `--figure-wobble`, and expanded TikZ libraries.
> - **Workflow & Colab hand builder**: `holograph batch`, auto-loaded `holograph.toml`, local `holograph web` UI (`127.0.0.1:7860`), and `colab/build_my_hand.ipynb` + `scripts/import_my_hand.sh`.

Much homework does not need to be written by hand: problems you can already solve get copied out again, and the handwriting requirement is a formality. Holograph does that part.

> ⭐ If Holograph is useful to you, please **star the repository**; it helps others find it.

- **Formulas**: XeLaTeX typesets every formula, table and number. Handwriting replaces each glyph and keeps the position TeX assigned.
- **Figures**: TikZ, pgfplots, circuitikz, tikz-cd and chemfig figures (force diagrams, circuits, plots, 3D surfaces, graphs, commutative diagrams, reaction schemes) are redrawn as freehand strokes, with labels in the same hand. Straight lines can optionally be ruler-straight.
- **Strokes**: Chinese characters, letters and digits are generated stroke by stroke by a neural network ([SDT](https://github.com/dailenson/SDT)); math symbols are real handwritten strokes. Each glyph has stroke order, joins and varying width. This is not a font with added noise, and repeated characters use different drafts.
- **Consistency**: Chinese, English, digits, math and figure labels share one hand: one of 15 presets, or a profile built from your own handwriting.
- **Output**: vector PDF or PNG in the style of an iPad notes export, or a photo, scan-app capture or flatbed scan; 26 paper templates, 4 pen types.
- **Requirements**: preset hands run on CPU. A GPU is needed only to build your own hand.

## Quick start

You need Python 3.10+ and XeLaTeX ([TeX Live](https://tug.org/texlive/) or [MacTeX](https://tug.org/mactex/)).

```bash
git clone https://github.com/Feynman724/holograph && cd holograph
pip install -e .                 # editable install: the code reads data/ inside the repository
holograph download               # the 15 preset hands and the symbol glyphs, ~210 MB, once
holograph render tests/courses/prob_zh.md --hand preset:neat --look pdf photo --out out/prob
```

You get `out/prob.pdf` (vector strokes, like an iPad export) and `out/prob_1_photo.jpg` (one photo per page).
<p align="center"><img src="docs/assets/looks.gif" width="420" alt="The same page as an iPad export, a photo of paper, a scan-app capture and a flatbed scan"></p>

`tests/courses/` has twenty example homeworks (calculus, linear algebra, probability, physics, chemistry, circuits, …) in Markdown and LaTeX.

## Figures

<p align="center"><img src="docs/assets/figures.png" width="860" alt="Hand-drawn common-emitter amplifier, instrumentation amplifier, 3D saddle surface, weighted graph, snake lemma and reaction scheme"></p>

Figures written with **TikZ, pgfplots, circuitikz, tikz-cd or chemfig** are compiled by XeLaTeX. Each vector path is resampled and redrawn as a freehand stroke; labels are written by the same formula writer as the text. The figures above were generated from [tests/figures/showcase_zh.md](tests/figures/showcase_zh.md). The default style is freehand; `--figure-style ruler` keeps straight lines straight. Embedded images (`![](plot.png)`) are placed on the page unchanged.

## How it works

<p align="center"><img src="docs/assets/pipeline.gif" width="760" alt="TeX boxes, then handwritten glyphs, then the hand's own layout"></p>

1. **Read** Markdown + LaTeX (or a `.tex` file) with pandoc.
2. **Typeset** every formula with XeLaTeX and keep each glyph's box.
3. **Write** each glyph as a pen trajectory: Chinese characters from a style-conditioned generator ([SDT](https://github.com/dailenson/SDT)), symbols from real handwritten strokes ([MathWriting](https://arxiv.org/abs/2404.10690)); a fresh draft for every occurrence.
4. **Loosen** the layout the way a hand does: size and baseline drift, spacing, slant, fractions a little off-centre (a page-style layer measured on real pages).
5. **Ink** with a pen model (gel, ballpoint, fountain, pencil) on a paper template, then export as a PDF, a PNG, a photo or a scan.

More in [docs/how-it-works.md](docs/how-it-works.md).

## Neural networks and open-source components

The characters are not a font with noise added. Chinese characters, letters and digits are written stroke by stroke by [SDT](https://github.com/dailenson/SDT), a Transformer handwriting generator trained on CASIA-OLHWDB: given 15 reference characters of a hand, it outputs pen trajectories with stroke order, joins and varying width. Our recognisers (ResNet, trained on CASIA-OLHWDB) keep only drafts they read correctly. Math symbols are real handwritten strokes from MathWriting.

| Part | Used |
|---|---|
| Handwriting generation | [SDT](https://github.com/dailenson/SDT) (CVPR 2023, MIT), Chinese and English models, run and fine-tuned with [PyTorch](https://pytorch.org) |
| Datasets | [CASIA-OLHWDB](https://nlpr.ia.ac.cn/databases/handwriting/Home.html) (training SDT and our recognisers, research use); [MathWriting](https://arxiv.org/abs/2404.10690) (handwritten math symbols, CC BY-NC-SA 4.0) |
| Typesetting | XeLaTeX (TeX Live / MacTeX), unicode-math, amsmath; [pandoc](https://pandoc.org) reads Markdown and `.tex` |
| Figures | TikZ / PGF, pgfplots, circuitikz, tikz-cd, chemfig |
| PDF | [PyMuPDF](https://github.com/pymupdf/PyMuPDF) reads TeX's output and homework PDFs and writes the vector PDF; [fontTools](https://github.com/fonttools/fonttools) measures glyph ink boxes |
| Rendering | NumPy, SciPy, OpenCV, Pillow, Matplotlib |

## Preset hands

<p align="center"><img src="docs/assets/hands.jpg" width="860" alt="The same solution in six of the preset hands"></p>

Select a hand with `--hand`: `neatest`, `hurried`, `round`, `slanted`, `cursive`, `big`, `small` and others (`holograph hands` lists all fifteen). Each preset blends several writers and is checked not to match any one of them. You can also [build your own](#your-own-hand) from homework written on an iPad.

## Why not a handwriting font?

<p align="center"><img src="docs/assets/comparison.png" width="820" alt="Printed, a handwriting font, font + jitter, and Holograph"></p>

A handwriting font repeats the same glyph and leaves the math printed. Adding noise to a font's strokes changes them only slightly; the shapes remain the font's. In Holograph a neural network writes each character stroke by stroke, so each 的 and each *x* is a separate draft, and formulas are in the same hand as the text.

## Usage

```bash
holograph hands                  # preset hands (and your own profiles)
holograph papers                 # paper templates
holograph render hw.tex --hand preset:hurried --paper grid5_blue --look photo --desk wood \
                 --pen gel-blue --messy 1.5 --header "Alice 2023010101 Physics" --page-numbers --out out/hw
```

| Option | What it does |
|---|---|
| `--hand` | `preset:<name>`: `neatest`, `neat`, `neat_slim`, `neat_round`, `neat_slant`, `neat_square`, `round`, `tall`, `wide`, `upright`, `slanted`, `cursive`, `hurried`, `big`, `small`; or the name of your own profile |
| `--paper` | a paper template (`holograph papers`); dark papers exist on screen only |
| `--look` | any of `ipad` (PNG), `pdf` (vector), `photo`, `scan`, `scanapp`; default `ipad pdf` |
| `--pen`, `--ink`, `--pen-width` | `gel`, `ballpoint`, `fountain`, `pencil`, with an ink: `gel-blue`, or `--ink r,g,b` / `#rrggbb` |
| `--desk`, `--stock`, `--deform`, `--light` | photos: desk (`wood`, `white_desk`, `cloth`, `book`, `stack`), paper stock, curl / crease / folded corner, light |
| `--messy` | layout from tidy (0) to hurried (3), default 1; `--messy-text` and `--messy-math` set prose and formulas apart |
| `--header`, `--page-numbers` | a header line on the first page; page numbers |
| `--strikeouts`, `--figure-style` | a share of words written wrong and crossed out; figures freehand or with a ruler |
| `--pages`, `--seed` | at most this many pages; another seed writes the same homework differently |
| `--config hw.toml` | the same options in a TOML / JSON file; the command line wins |

```toml
# hw.toml
input = "hw.md"
hand = "preset:neat"
paper = "dots5"
look = ["pdf", "photo"]
pen = "ballpoint-darkblue"
out = "out/hw"
```

What the input may contain (multi-line derivations, cases, matrices, `\ce{}` chemistry, `siunitx` units, tables, numbered sub-questions, proofs, code, TikZ / pgfplots / circuitikz figures drawn by hand, pasted images) is listed in [docs/input.md](docs/input.md).

<p align="center"><img src="docs/assets/samples.jpg" width="900" alt="Pages in different hands, papers and looks"></p>

## Your own hand

Build a profile from homework you wrote on an iPad (GoodNotes, Notability, Notes … exported as PDF), and fill in letters, digits and symbols with a one-page glyph sheet:

```bash
holograph profile --pdfs my_homework/ --name alice              # minutes; --mode quality fine-tunes (< 30 min)
holograph profile --sheet filled_sheet.pdf --name alice         # or a photo of the printed sheet, or the web sheet's JSON
holograph sheet --out sheets/                                   # blank sheets (PDF + a web page) to send to others
holograph render hw.md --hand alice --out out/hw
```

This needs an NVIDIA GPU and the models listed in [docs/own-hand.md](docs/own-hand.md). Chinese needs a few hundred of your characters before it looks like you. Your homework, sheets and profile stay on your machine (`data/p3/<name>`, ignored by git).

## Data, models and licences

- **Code**: [MIT](LICENSE).
- **Preset hands and symbol glyphs** (`holograph download`): [CC BY-NC-SA 4.0](DATA_LICENSE.md), non-commercial. They contain characters generated by SDT and handwritten symbols from MathWriting (CC BY-NC-SA 4.0). They contain **no CASIA data**: the generators were trained on CASIA-OLHWDB (research use only), but the released hands hold only generated drafts, MathWriting strokes and page-style statistics.
- Each preset blends several writers, so it is no real person's handwriting.
- Output written with the preset hands follows the data licence: **non-commercial use**.
- Dependencies keep their own licences; note that **PyMuPDF is AGPL-3.0** and the bundled pandoc is GPL. See [NOTICE.md](NOTICE.md). Images in `docs/assets/` are CC BY-NC-SA 4.0.

**Use.** Holograph writes your homework out by hand for you. Whether a generated handwritten copy may be handed in is set by each course; you are responsible for how you use it.

## Citation

```bibtex
@software{holograph2026,
  title  = {Holograph: LaTeX solutions, handwritten},
  author = {Sun, Feynman},
  year   = {2026},
  url    = {https://github.com/Feynman724/holograph}
}
```

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

Built on [SDT](https://github.com/dailenson/SDT) (Dai et al., CVPR 2023), [MathWriting](https://arxiv.org/abs/2404.10690) (Gervais et al., 2024), [CASIA-OLHWDB](https://nlpr.ia.ac.cn/databases/handwriting/Home.html) (Liu et al., ICDAR 2011) and [Make Me a Hanzi](https://github.com/skishore/makemeahanzi).

---

## 中文说明

**Holograph 替你写作业。** 把 Markdown + LaTeX（或 `.tex`）写的解答交给它，神经网络一笔一笔写成手写稿，公式和图也包括在内。输出为 iPad 风格的 PDF，或纸张照片、扫描件。

▶ [37 秒视频](https://blog.oppenheimer123.xyz/projects/holograph/#film)：一条公式从 TeX 排版到手写，再到整页。

现在很多作业没必要自己一笔一笔写：会做的题要再抄一遍，要求手写也只是形式。这一步交给它。

> ⭐ 如果对你有用，欢迎点右上角的 **Star**，方便其他人找到这个项目。

- **公式**：公式、表格、编号由 XeLaTeX 排版，手写只替换字形，不改变位置。
- **图**：TikZ、pgfplots、circuitikz、tikz-cd、chemfig 编写的图（受力图、电路图、函数图、三维曲面、带权图、交换图、反应方程式）重绘为手画笔画，标注使用同一套字迹。示例源码见 `tests/figures/showcase_zh.md`。默认徒手风格，`--figure-style ruler` 时直线保持笔直。
- **笔迹**：汉字、字母和数字由神经网络（SDT）一笔一笔生成，数学符号取自真人笔迹，有笔顺、连笔和粗细变化。不是字体加扰动，重复出现的字取不同的稿。
- **字迹一致**：中文、英文、数字、公式和图中标注使用同一套字迹。15 套预设用 `--hand` 切换（最工整、工整、圆润、右斜、连笔、潦草、字大、字小等），也可以用自己的字迹建档。
- **输出**：26 种纸张、4 种笔；照片可设置纸张、光照、卷边和折痕。预设字迹只需要 CPU。

**上手**（需要 Python 3.10+ 和 XeLaTeX：TeX Live 或 MacTeX）：

```bash
git clone https://github.com/Feynman724/holograph && cd holograph
pip install -e .            # 国内可加 -i https://pypi.tuna.tsinghua.edu.cn/simple
holograph download          # 下载 15 套预设字迹和符号字形，约 210 MB，只需一次
holograph render tests/courses/prob_zh.md --hand preset:neat --look pdf photo --out out/prob
```

- `holograph hands`、`holograph papers` 列出字迹和纸张；`holograph render -h` 看全部选项（上面英文表格里有说明）。
- 下载慢时，可以在浏览器里打开 [Releases](https://github.com/Feynman724/holograph/releases) 手动下载数据包，再运行 `holograph download --file <数据包>`。
- 用自己的字迹：交几份 iPad 手写作业 PDF，`holograph profile --pdfs 我的作业/ --name 张三`；字母、数字、符号用收集单补（`holograph sheet --out 收集单/`）。需要 NVIDIA GPU，见 [docs/own-hand.md](docs/own-hand.md)。你的作业、收集单和字迹档案只留在自己的机器上。
- 支持的输入：多行推导、分段函数、矩阵、化学方程式、单位、表格、编号小题、证明、代码，以及 TikZ / pgfplots / circuitikz 等宏包画的图，详见 [docs/input.md](docs/input.md)。
- **许可**：代码 MIT；预设字迹和符号字形是 CC BY-NC-SA 4.0，仅限非商业使用。依赖库各有许可，其中 PyMuPDF 是 AGPL-3.0，见 [NOTICE.md](NOTICE.md)。数据包里没有 CASIA 的原始数据，只有模型生成的字、MathWriting 的符号笔迹和统计参数。
- **神经网络和开源技术**：字不是字体加扰动。汉字、字母和数字由 [SDT](https://github.com/dailenson/SDT)（CVPR 2023，在 CASIA-OLHWDB 上训练的 Transformer 手写生成网络）一笔一笔写出，我们训练的识别网络只保留认得出的稿；数学符号取自 MathWriting 的真人笔迹。排版用 XeLaTeX 和 pandoc，画图用 TikZ、pgfplots、circuitikz、tikz-cd、chemfig，PDF 用 PyMuPDF 和 fontTools，深度学习用 PyTorch。
- **使用**：生成的手写作业能否提交由各门课自己规定，使用后果由使用者自行负责。

项目主页和在线演示：<https://blog.oppenheimer123.xyz/projects/holograph/>

## Star History

<a href="https://www.star-history.com/#Feynman724/holograph&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=Feynman724/holograph&type=Date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=Feynman724/holograph&type=Date" />
    <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=Feynman724/holograph&type=Date" />
  </picture>
</a>

---

<p align="center">⭐ <b>Star</b> the repository if it is useful · 有用的话欢迎 Star · <a href="https://github.com/Feynman724/holograph/issues">Issues</a></p>
