"""holograph 命令行。

  holograph render hw.md --hand preset:neat --paper grid5_blue --look pdf photo --desk wood \
                    --pen gel-blue --messy 1 --out hw
  holograph render hw.md --config hw.toml          # 选项写在配置文件里，命令行上的优先
  holograph hands                                  # 预设字迹和本机的档案
  holograph papers                                 # 纸张
  holograph profile --pdfs 我的作业/ --name 张三 [--mode fast|quality]
  holograph profile --sheet 填好的.pdf | holograph_short_zh.json | 1.jpg 2.jpg ... --name 张三
  holograph sheet --out 发给同学/                   # 收集单的 PDF 和网页版
  holograph download                               # 下载预设字迹和符号字形（第一次用之前）

render 转成 python -m p3.write 的参数，profile 依次运行 p3.auto / p3.calibrate 或 p11.read / p11.build，
它们的内部逻辑不变。
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

from holograph import __version__
from holograph import env
from holograph.env import UserError

LOOKS = ["ipad", "pdf", "photo", "scan", "scanapp"]
PENS = ["gel", "ballpoint", "fountain", "pencil"]
INKS = ["black", "gel", "blue", "darkblue", "red", "green", "graphite"]
DESKS = ["wood", "white_desk", "cloth", "book", "stack"]
DESK_ALIAS = {"white": "white_desk", "desk": "white_desk", "木桌": "wood", "白桌": "white_desk", "布": "cloth",
              "书": "book", "纸堆": "stack"}
STOCKS = ["print", "spiral", "exercise", "notebook", "scratch", "legal"]
DEFORMS = ["flat", "curl", "crease", "wrinkle", "corner"]
LIGHTS = ["daylight", "lamp", "shadow", "flash", "classroom", "warm_desk"]
STRIKE_STYLES = ["auto", "single", "double", "scribble"]
SHEETS = ["short_zh", "long_zh", "short_en", "long_en"]
SHEET_PDF = {"short_zh": "holograph_收集单_短表.pdf", "long_zh": "holograph_收集单_长表.pdf",
             "short_en": "holograph_sheet_short.pdf", "long_en": "holograph_sheet_long.pdf"}
SHEET_ZH = {"short_zh": "中文短表，约 5 分钟", "long_zh": "中文长表，约 15 分钟",
            "short_en": "英文短表，约 5 分钟", "long_en": "英文长表，约 15 分钟"}
IMG_EXT = (".jpg", ".jpeg", ".png", ".heic", ".tif", ".tiff", ".bmp", ".webp")

# argparse 自带的英文报错，换成中文
_ARGPARSE_ZH = [("the following arguments are required", "缺少必填参数"), ("invalid choice", "不认识的取值"),
                ("choose from", "可选"), ("unrecognized arguments", "不认识的参数"),
                ("expected one argument", "后面要跟一个值"), ("expected at least one argument", "后面至少要跟一个值"),
                ("invalid float value", "不是数字"), ("invalid int value", "不是整数"),
                ("not allowed with argument", "不能和这个参数一起用")]


class Parser(argparse.ArgumentParser):
    def error(self, message):
        for en, zh in _ARGPARSE_ZH:
            message = message.replace(en, zh)
        self.print_usage(sys.stderr)
        sys.stderr.write(f"出错：{message}\n用 {self.prog} -h 看全部选项。\n")
        sys.exit(2)


# ------------------------------------------------------------------ render / batch

def _add_render_options(p):
    p.add_argument("--config", help="配置文件 .toml 或 .json，键名和选项同名（hand、paper、look ...），命令行上的优先")
    p.add_argument("--hand", help="字迹：preset:<预设名>（如 preset:neat），或自己的档案名。holograph hands 列出全部")
    p.add_argument("--paper", help="纸张模板（默认 ruled_cream）。holograph papers 列出全部")
    p.add_argument("--look", nargs="+", help="出什么样子，可多选：ipad（PNG）pdf（矢量 PDF）photo（手机照片）"
                                             "scan（扫描）scanapp（扫描 App）。默认 ipad pdf")
    p.add_argument("--pen", help="笔：gel ballpoint fountain pencil；也可以连墨色写，如 gel-blue")
    p.add_argument("--ink", help="墨色：" + " ".join(INKS) + "，或 r,g,b，或 #rrggbb（默认按纸张）")
    p.add_argument("--pen-width", type=float, help="笔粗细倍数（默认 1）")
    p.add_argument("--desk", "--background", dest="desk", help="照片里的桌面背景：" + " ".join(DESKS))
    p.add_argument("--stock", help="照片里纸的种类：" + " ".join(STOCKS))
    p.add_argument("--deform", help="纸的变形：" + " ".join(DEFORMS))
    p.add_argument("--light", help="光照：" + " ".join(LIGHTS))
    p.add_argument("--scan-mode", help="扫描 App 的滤镜：color gray bw")
    p.add_argument("--messy", type=float, help="工整到潦草：0 工整，1 原样（默认），2 赶时间，最大 3")
    p.add_argument("--messy-text", type=float, help="只调文字的潦草程度")
    p.add_argument("--messy-math", type=float, help="只调公式的潦草程度")
    p.add_argument("--header", help="第一页顶上写的表头，如 \"张三 2023010101 大学物理\"")
    p.add_argument("--page-numbers", action="store_true", default=None, help="每页底下写页码")
    p.add_argument("--strikeouts", type=float, help="写错再划掉的比例（默认 0）")
    p.add_argument("--strike-style", choices=STRIKE_STYLES, help="划掉样式：" + " ".join(STRIKE_STYLES))
    p.add_argument("--figure-style", help="图：freehand（徒手，默认）或 ruler（用尺子画直线）")
    p.add_argument("--figure-wobble", type=float, help="手绘图抖动倍数（默认 1.0）")
    p.add_argument("--pages", type=int, help="最多写几页")
    p.add_argument("--seed", type=int, help="随机种子：换一个数，同一份作业写出来就不一样")
    p.add_argument("--debug", action="store_true", help="出错时打出完整的 Python 报错")


def render_parser(sub):
    p = sub.add_parser("render", help="把作业写成手写的 PDF / 照片",
                       description="把 Markdown（主要）或 .tex 写的作业写成手写的样子。",
                       formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog="例子：\n  holograph render hw.md --hand preset:neat --look ipad pdf --out out/hw\n"
                              "  holograph render hw.tex --hand 张三 --paper grid5_blue --look photo --desk wood "
                              "--pen gel-blue\n  holograph render hw.md --config hw.toml\n\n"
                              "其余 p3.write 的选项可以放在 -- 后面原样传过去。")
    p.add_argument("input", nargs="?", help="作业文件：.md（Markdown + LaTeX 公式）或 .tex")
    _add_render_options(p)
    p.add_argument("--out", help="输出前缀或目录，如 out/hw（得到 out/hw.pdf、out/hw_1_ipad.png ...）；"
                                 "默认在作业文件旁边，叫 <文件名>_手写")
    p.set_defaults(func=cmd_render)
    return p


def batch_parser(sub):
    p = sub.add_parser("batch", help="批量把多个 .md / .tex 文件写成手写",
                       description="依次渲染一个或多个 .md / .tex 文件（或目录里的全部 .md / .tex）。",
                       formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog="例子：\n  holograph batch hw1.md hw2.md --hand preset:neat --out-dir out/\n"
                              "  holograph batch docs/ --hand preset:neat --look pdf --out-dir out/")
    p.add_argument("inputs", nargs="+", help="一个或多个 .md / .tex 文件或目录")
    p.add_argument("--out-dir", default="out", help="输出目录（默认 out）")
    _add_render_options(p)
    p.set_defaults(func=cmd_batch)
    return p


def web_parser(sub):
    p = sub.add_parser("web", help="启动本地网页界面，在浏览器里预览和生成手写",
                       description="启动本地 HTTP 网页界面（仅绑定本机地址，零外部依赖）。")
    p.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    p.add_argument("--port", type=int, default=7860, help="监听端口（默认 7860）")
    p.add_argument("--no-open", action="store_true", help="启动后不自动打开浏览器")
    p.add_argument("--debug", action="store_true", help="出错时打出完整的 Python 报错")
    p.set_defaults(func=cmd_web)
    return p


DEFAULTS = {"paper": "ruled_cream", "look": ["ipad", "pdf"]}


def load_config(path):
    if not os.path.exists(path):
        raise UserError(f"找不到配置文件 {path}。")
    try:
        if path.endswith(".json"):
            cfg = json.load(open(path, encoding="utf-8"))
        else:
            try:
                import tomllib
            except ImportError:                       # Python < 3.11
                import tomli as tomllib
            cfg = tomllib.load(open(path, "rb"))
    except UserError:
        raise
    except Exception as e:
        raise UserError(f"配置文件 {path} 读不了：{e}", "TOML 写成 hand = \"preset:neat\"，JSON 写成 {\"hand\": \"preset:neat\"}。")
    if isinstance(cfg.get("render"), dict):            # 也可以写在 [render] 一节里
        cfg = {**{k: v for k, v in cfg.items() if k != "render"}, **cfg["render"]}
    return {k.replace("-", "_"): v for k, v in cfg.items()}


_RENDER_CFG_KEYS = {
    "input", "hand", "paper", "look", "pen", "ink", "pen_width", "desk", "background", "stock", "deform",
    "light", "scan_mode", "messy", "messy_text", "messy_math", "header", "page_numbers", "strikeouts",
    "strike_style", "figure_style", "figure_wobble", "pages", "seed", "out", "engine", "no_calib", "extra",
}


def _find_default_config(cwd):
    for p in (os.path.join(cwd, "holograph.toml"), os.path.expanduser("~/.config/holograph/config.toml")):
        if os.path.isfile(p):
            return p
    return None


def _apply_config(a, extra, cwd, ignore_io=False):
    if a.config:
        cpath = env.absolute(a.config, cwd)
        auto = False
    else:
        cpath = _find_default_config(cwd)
        auto = True
    if not cpath:
        return extra
    cfg = load_config(cpath)
    bad = sorted(set(cfg) - _RENDER_CFG_KEYS)
    if bad:
        raise UserError(f"配置文件里有不认识的键：{' '.join(bad)}",
                        "可用的键：" + " ".join(sorted(k for k in _RENDER_CFG_KEYS if k != "background")))
    cdir = os.path.dirname(cpath)
    for k, v in cfg.items():
        if (auto or ignore_io) and k in ("input", "out"):
            continue
        k = "desk" if k == "background" else k
        if getattr(a, k, None) is None:
            if k in ("input", "out") and isinstance(v, str):
                v = env.absolute(v, cdir)        # 配置文件里的路径相对配置文件
            setattr(a, k, v)
    return list(cfg.get("extra", [])) + extra


def _prepare_render(a, extra):
    if isinstance(a.look, str):
        a.look = a.look.split()
    for k, v in DEFAULTS.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if not a.hand:
        raise UserError("没有选字迹（--hand）。", "预设写 --hand preset:neat，自己的档案写 --hand <档案名>；holograph hands 列出全部。")

    # 字迹、纸、样子、笔
    name = env.resolve_hand(str(a.hand))
    paper = env.resolve_paper(a.paper)
    bad = [l for l in a.look if l not in LOOKS]
    if bad:
        raise UserError(f"不认识的样子：{' '.join(bad)}", "可选：" + " ".join(LOOKS))
    pen, ink = a.pen, a.ink
    if pen and "-" in pen and pen.split("-", 1)[0] in PENS:
        pen, ink2 = pen.split("-", 1)
        ink = ink or ink2
    if pen and pen not in PENS:
        raise UserError(f"不认识的笔：{a.pen}", "可选：" + " ".join(PENS) + "（可连墨色写，如 gel-blue）")
    if ink:
        ink = str(ink)
        if ink.startswith("#") and len(ink) == 7:
            ink = ",".join(str(int(ink[i:i + 2], 16)) for i in (1, 3, 5))
        if "," in ink:
            if len(ink.split(",")) != 3 or not all(v.strip().isdigit() for v in ink.split(",")):
                raise UserError(f"墨色 {ink} 看不懂。", "写成 blue、30,44,110 或 #1e2c6e。")
        elif ink not in INKS:
            raise UserError(f"不认识的墨色：{ink}", "可选：" + " ".join(INKS) + "，或 r,g,b，或 #rrggbb")
    desk = DESK_ALIAS.get(a.desk, a.desk) if a.desk else None
    for val, opts, what in ((desk, DESKS, "桌面背景"), (a.stock, STOCKS, "纸的种类"), (a.deform, DEFORMS, "纸的变形"),
                            (a.light, LIGHTS, "光照"), (a.scan_mode, ["color", "gray", "bw"], "扫描滤镜"),
                            (a.figure_style, ["freehand", "ruler"], "图的画法"),
                            (a.strike_style, STRIKE_STYLES, "划掉样式")):
        if val and val not in opts:
            raise UserError(f"不认识的{what}：{val}", "可选：" + " ".join(opts))
    if a.messy is not None and not 0 <= a.messy <= 3:
        raise UserError("--messy 要在 0 到 3 之间。", "0 工整，1 原样，2 赶时间。")

    # 外部程序和数据
    engine = getattr(a, "engine", None)
    no_calib = getattr(a, "no_calib", None)
    if (engine or "tex") == "tex" and "--engine" not in extra:
        env.check_pandoc()
        env.check_tex()
    env.need_files(env.RENDER_DATA, "写字")

    def build_argv(md, out):
        argv = ["--name", name, "--md", md, "--paper", paper, "--look", *a.look, "--out", out]
        for opt, val in (("--pen", pen), ("--ink", ink), ("--pen-width", a.pen_width), ("--background", desk),
                         ("--stock", a.stock), ("--deform", a.deform), ("--light", a.light),
                         ("--scan-mode", a.scan_mode), ("--messy", a.messy), ("--messy-text", a.messy_text),
                         ("--messy-math", a.messy_math), ("--header", a.header), ("--strikeouts", a.strikeouts),
                         ("--strike-style", a.strike_style), ("--figure-style", a.figure_style),
                         ("--figure-wobble", a.figure_wobble), ("--pages", a.pages), ("--seed", a.seed),
                         ("--engine", engine)):
            if val is not None:
                argv += [opt, str(val)]
        if a.page_numbers:
            argv.append("--page-numbers")
        if no_calib:
            argv.append("--no-calib")
        argv += extra
        return argv

    return name, paper, build_argv


def _check_input_file(md):
    if not os.path.exists(md):
        raise UserError(f"找不到作业文件 {md}。")
    if not md.lower().endswith((".md", ".markdown", ".tex", ".txt")):
        raise UserError(f"{os.path.basename(md)} 不是 .md 或 .tex 文件。",
                        "Markdown 解答存成 .md，LaTeX 存成 .tex（整份文档或只有正文都行）。")


def _recent_outputs(out, t0):
    base, od = os.path.basename(out), os.path.dirname(out) or "."
    return sorted(f for f in os.listdir(od)
                  if (f == base + ".pdf" or re.fullmatch(re.escape(base) + r"_\d+_[a-z]+\.(png|jpg)", f))
                  and os.path.getmtime(os.path.join(od, f)) >= t0 - 1)


def cmd_render(a, extra, cwd):
    extra = _apply_config(a, extra, cwd)
    if not a.input:
        raise UserError("没有给作业文件。", "holograph render 作业.md --hand preset:neat")
    md = env.absolute(a.input, cwd)
    _check_input_file(md)
    name, paper, build_argv = _prepare_render(a, extra)

    # 输出位置：hw.pdf / hw.png -> 前缀 hw；目录 -> 目录/<文件名>
    stem = os.path.splitext(os.path.basename(md))[0]
    if a.out:
        out = env.absolute(a.out, cwd)
        if a.out.endswith(("/", os.sep)) or os.path.isdir(out):
            out = os.path.join(out, stem)
        elif out.lower().endswith((".pdf", ".png", ".jpg", ".jpeg")):
            out = os.path.splitext(out)[0]
    else:
        out = os.path.join(os.path.dirname(md), stem + "_手写")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    argv = build_argv(md, out)
    hand_zh = (f"预设 {name[7:]}（{env.PRESETS.get(name[7:], '')}）" if name.startswith("preset_") else f"档案 {name}")
    print(f"holograph：用{hand_zh}写 {os.path.basename(md)}，纸 {paper}，样子 {' '.join(a.look)}", flush=True)
    t0 = time.time()
    run_write(argv)
    dt = time.time() - t0
    files = _recent_outputs(out, t0)
    print(f"完成，用时 {dt:.1f} 秒。输出在 {os.path.dirname(out)}：" + ("  ".join(files) if files else "（没有文件）"))


def cmd_batch(a, extra, cwd):
    extra = _apply_config(a, extra, cwd, ignore_io=True)
    name, paper, build_argv = _prepare_render(a, extra)

    files = []
    for item in a.inputs:
        p = env.absolute(item, cwd)
        if os.path.isdir(p):
            found = sorted(
                os.path.join(p, fn) for fn in os.listdir(p)
                if os.path.isfile(os.path.join(p, fn)) and fn.lower().endswith((".md", ".markdown", ".tex"))
            )
            if not found and len(a.inputs) == 1:
                raise UserError(f"目录 {p} 里没有 .md 或 .tex 文件。")
            files.extend(found)
        else:
            files.append(p)
    if not files:
        raise UserError("没有找到可写的 .md 或 .tex 文件。", "holograph batch 作业1.md 作业2.md --hand preset:neat")

    out_dir = env.absolute(a.out_dir, cwd)
    os.makedirs(out_dir, exist_ok=True)
    hand_zh = (f"预设 {name[7:]}（{env.PRESETS.get(name[7:], '')}）" if name.startswith("preset_") else f"档案 {name}")
    total = len(files)
    print(f"holograph 批量：共 {total} 个文件，用{hand_zh}，纸 {paper}，样子 {' '.join(a.look)} -> {out_dir}", flush=True)

    ok, fail = 0, 0
    t_all = time.time()
    for idx, md in enumerate(files, 1):
        stem = os.path.splitext(os.path.basename(md))[0]
        out = os.path.join(out_dir, stem)
        print(f"[{idx}/{total}] 正在写 {os.path.basename(md)} -> {out}", flush=True)
        t0 = time.time()
        try:
            _check_input_file(md)
            run_write(build_argv(md, out))
            dt = time.time() - t0
            outs = _recent_outputs(out, t0)
            ok += 1
            print(f"[{idx}/{total}] 完成（{dt:.1f} 秒）：" + ("  ".join(outs) if outs else stem), flush=True)
        except KeyboardInterrupt:
            raise
        except UserError as e:
            fail += 1
            sys.stderr.write(f"[{idx}/{total}] 失败（{os.path.basename(md)}）：{e.msg}\n"
                             + (f"  怎么办：{e.hint}\n" if e.hint else ""))
        except Exception as e:
            if a.debug and total == 1:
                raise
            fail += 1
            sys.stderr.write(f"[{idx}/{total}] 失败（{os.path.basename(md)}）：{explain(e)}\n")

    dt_all = time.time() - t_all
    print(f"\n批量完成：成功 {ok} / 失败 {fail}（共 {total} 个，用时 {dt_all:.1f} 秒）", flush=True)
    if fail:
        raise UserError(f"批量渲染有 {fail} 个文件失败（成功 {ok} / 失败 {fail}）。",
                        "检查上面失败文件的报错，可加 --debug 查看详细堆栈。")


def cmd_web(a, extra, cwd):
    from holograph.web import serve
    serve(host=a.host, port=a.port, open_browser=not a.no_open)


def run_write(argv):
    """在本进程里跑 p3.write.main()。没有 GPU 时，预设里没有现成字形的汉字跳过并提示，而不是报 CUDA 错。"""
    import p3.write as W
    from p3.auto import is_cjk
    orig = W.Profile.ensure

    def ensure(self, chars, *args, **kw):
        need = sorted(c for c in chars if is_cjk(c) and c not in self.gen["own_cjk"] and not self.gen["cjk"].get(c))
        if not need:
            return []
        why = None
        if env.gpu_ok():
            try:
                env.need_sdt()
                env.need_files(env.GEN_DATA, "生成新汉字")
                return orig(self, chars, *args, **kw)
            except UserError as e:
                why = e.msg
        got = self.borrow(need)                      # without the GPU setup: from another preset hand
        if got:
            print(f"提示：这套字迹的字库里没有 {''.join(sorted(got))}，借用了另一套预设字迹的写法。", flush=True)
        left = [c for c in need if c not in got]
        if left:
            print(f"提示：{why or '没有可用的 GPU'}，下面 {len(left)} 个汉字哪套字迹里都没有，先跳过：{''.join(left)}\n"
                  f"  （在有 GPU 的机器上写一次，生成的字会存进字迹档案，以后没有 GPU 也能用。）", flush=True)
        return left

    W.Profile.ensure = ensure
    old = sys.argv
    sys.argv = ["p3.write"] + argv
    try:
        W.main()
    finally:
        sys.argv = old
        W.Profile.ensure = orig


# ------------------------------------------------------------------ hands / papers

def cmd_hands(a, extra, cwd):
    print("预设字迹（--hand preset:<名字>；每套由几位公开数据集书写者混合而成，不对应任何真人）：")
    ps = env.presets()
    for n, zh, ok in ps:
        print(f"  preset:{n:<12} {zh}" + ("" if ok else "    （本机没有装，见 README）"))
    if not any(ok for _, _, ok in ps):
        print("  本机还没有预设字迹：先运行 holograph download。")
    pr = env.profiles()
    print("\n本机自己的字迹档案（--hand <名字>）：")
    if not pr:
        print("  还没有。用 holograph profile --pdfs ... 或 --sheet ... 建一个。")
    for n, calib, src in pr:
        print(f"  {n:<20} {('来自' + src) if src else ''}{'' if calib else '    （没校准，写出来可能偏整齐）'}")


def cmd_papers(a, extra, cwd):
    ps = env.papers()
    print(f"纸张模板（--paper <名字>），共 {len(ps)} 种：")
    for n, zh, screen in ps:
        print(f"  {n:<20} {zh}")
    print("\n深色底只能出 ipad 和 pdf，不能出照片。每种纸的样子：python -m p9.papers --out <目录> 画出全部。")


# ------------------------------------------------------------------ profile

def profile_parser(sub):
    p = sub.add_parser("profile", help="建自己的字迹档案：交作业 PDF 或填好的收集单",
                       description="建自己的字迹档案。两条路任选：交 iPad 手写的作业 PDF（--pdfs），"
                                   "或交填好的收集单（--sheet：iPad 上写好导出的 PDF、网页版下载的 JSON、"
                                   "打印后拍的照片，或 p11.read 读出的导出目录）。需要 GPU。",
                       formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog="例子：\n  holograph profile --pdfs 我的作业/ --name 张三 --mode fast\n"
                              "  holograph profile --sheet holograph_收集单_短表_已填.pdf --name 张三\n"
                              "  holograph profile --sheet holograph_short_zh.json --name 张三\n"
                              "  holograph profile --sheet 1.jpg 2.jpg 3.jpg --name 张三")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--pdfs", help="放手写作业 PDF 的文件夹（或单个 PDF）")
    src.add_argument("--sheet", nargs="+", help="填好的收集单：一个 PDF、一个 JSON、几张照片，或一个导出目录")
    p.add_argument("--name", required=True, help="档案名，之后用 --hand <档案名> 写")
    p.add_argument("--mode", default="fast", choices=["fast", "quality"],
                   help="fast：不微调，几分钟（默认）；quality：在 GPU 上微调汉字模型，半小时以内")
    p.add_argument("--sheet-kind", choices=SHEETS, help="收集单 PDF 的页码方块丢了时，说明是哪套表")
    p.add_argument("--force", action="store_true", help="已有同名档案时覆盖重建")
    p.add_argument("--debug", action="store_true", help="出错时打出完整的 Python 报错")
    p.set_defaults(func=cmd_profile)
    return p


def _run(step, k, n, args):
    print(f"\n[{k}/{n}] {step}：python {' '.join(args)}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable] + args, cwd=env.ROOT, env=dict(os.environ))
    if r.returncode != 0:
        raise UserError(f"“{step}”这一步失败了（退出码 {r.returncode}），上面是它的输出。",
                        "常见原因：GPU 显存不够（换一张空闲的卡：CUDA_VISIBLE_DEVICES=1）、"
                        "PDF 里没有笔迹、照片没拍全四个角的黑块。")
    dt = time.time() - t
    print(f"[{k}/{n}] {step} 完成，{dt:.0f} 秒", flush=True)
    return dt


def cmd_profile(a, extra, cwd):
    name = a.name.strip()
    if not name or "/" in name or "\\" in name or name.startswith((".", "preset_")) or name in env._NOT_PROFILES:
        raise UserError(f"档案名 “{a.name}” 不能用。", "不要带 / 或 \\，不要以 . 或 preset_ 开头。")
    if not a.pdfs and not a.sheet:
        raise UserError("要给 --pdfs（作业 PDF 所在文件夹）或 --sheet（填好的收集单）。", "holograph profile -h 看例子。")
    d = f"data/p3/{name}"
    if os.path.isdir(d) and os.listdir(d) and not a.force:
        raise UserError(f"已经有叫 “{name}” 的档案（{env.ROOT}/{d}）。",
                        "换个名字，或者加 --force 覆盖重建。")
    env.need_gpu("建字迹档案")
    env.need_sdt()
    env.need_files(env.PROFILE_DATA, "建档")
    t0 = time.time()
    if a.force and os.path.isdir(d):
        shutil.rmtree(d)
    if a.pdfs:
        src = env.absolute(a.pdfs, cwd)
        if os.path.isfile(src) and src.lower().endswith(".pdf"):
            tmp = os.path.join("tmp", "profile_pdfs", name)
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            shutil.copy(src, tmp)
            src = os.path.abspath(tmp)
        if not os.path.isdir(src):
            raise UserError(f"找不到 {src}。", "--pdfs 给一个放 PDF 的文件夹。")
        pdfs = [f for f in os.listdir(src) if f.lower().endswith(".pdf")]
        if not pdfs:
            raise UserError(f"{src} 里没有 PDF 文件。")
        print(f"holograph：用 {len(pdfs)} 份作业 PDF 建档 “{name}”（{a.mode} 模式）", flush=True)
        procs = str(min(48, os.cpu_count() or 4))
        _run("从作业里收字、量风格", 1, 2, ["-m", "p3.auto", "prepare", "--pdfs", src, "--name", name, "--mode", a.mode,
                                         "--procs", procs])
        _run("校准不规整程度", 2, 2, ["-m", "p3.calibrate", "--name", name])
    else:
        files = [env.absolute(f, cwd) for f in a.sheet]
        for f in files:
            if not os.path.exists(f):
                raise UserError(f"找不到 {f}。")
        if len(files) == 1 and os.path.isdir(files[0]):
            dd = files[0]
            if os.path.exists(os.path.join(dd, "meta.json")):          # 已经读好的导出目录
                export = dd
                files = []
            else:                                                     # 一个放照片或 PDF 的文件夹
                files = sorted(os.path.join(dd, f) for f in os.listdir(dd)
                               if f.lower().endswith(IMG_EXT + (".pdf", ".json")))
                if not files:
                    raise UserError(f"{dd} 里没有收集单的 PDF、JSON 或照片。")
        if files:
            ext = {os.path.splitext(f)[1].lower() for f in files}
            if ext <= {".json"} and len(files) == 1:
                how, args = "web", ["--json", files[0]]
            elif ext <= {".pdf"} and len(files) == 1:
                how, args = "pdf", ["--pdf", files[0]] + (["--sheet", a.sheet_kind] if a.sheet_kind else [])
            elif ext <= set(IMG_EXT):
                how, args = "photo", ["--images", *heic_to_jpg(files, name)]
            else:
                raise UserError("--sheet 要么是一个 PDF，要么是一个 JSON，要么是几张照片，不能混着给。")
            export = os.path.join("data/p11/export", name)
            what = {"web": "读网页版收集单", "pdf": "读 iPad 上写的收集单 PDF", "photo": "读收集单照片"}[how]
            print(f"holograph：用收集单建档 “{name}”（{a.mode} 模式）", flush=True)
            _run(what, 1, 2, ["-m", "p11.read", how, *args, "--name", name])
            k, n = 2, 2
        else:
            print(f"holograph：用已读好的收集单 {export} 建档 “{name}”（{a.mode} 模式）", flush=True)
            k, n = 1, 1
        _run("建档并校准", k, n, ["-m", "p11.build", "--export", export, "--name", name, "--mode", a.mode])
    if not env.profile_ready(d):
        raise UserError(f"建档的步骤跑完了，但 {d} 里没有 kit.pkl / gen.pkl。", "看上面的输出找原因。")
    print(f"\n档案 “{name}” 建好了，共用时 {(time.time() - t0) / 60:.1f} 分钟，在 {env.ROOT}/{d}。\n"
          f"写作业：holograph render 作业.md --hand {name}\n"
          f"不想要了就删掉 {d}" + (f" 和 data/p11/export/{name}" if os.path.isdir(f"data/p11/export/{name}") else "") + "。")


def heic_to_jpg(files, name):
    """iPhone 的 HEIC 照片 OpenCV 读不了：先转成 JPG（要 pillow-heif，pip install -e .[photo]）"""
    heic = [f for f in files if f.lower().endswith(".heic")]
    if not heic:
        return files
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
        from PIL import Image
    except ImportError:
        raise UserError("有 HEIC 格式的照片，要先装 pillow-heif 才能读。",
                        "pip install -e .[photo]，或者在手机上把照片导出成 JPG。")
    tmp = os.path.join(env.ROOT, "tmp", "sheet_photos", name)
    os.makedirs(tmp, exist_ok=True)
    out = []
    for f in files:
        if f in heic:
            g = os.path.join(tmp, os.path.splitext(os.path.basename(f))[0] + ".jpg")
            Image.open(f).convert("RGB").save(g, quality=95)
            out.append(g)
        else:
            out.append(f)
    return out


# ------------------------------------------------------------------ sheet

def cmd_sheet(a, extra, cwd):
    out = env.absolute(a.out, cwd)
    os.makedirs(out, exist_ok=True)
    which = SHEETS if (not a.which or "all" in a.which) else a.which
    done = []
    if a.format in ("pdf", "both"):
        for s in which:
            src = os.path.join("glyphsheet/p11", SHEET_PDF[s])
            if not os.path.exists(src):
                raise UserError(f"仓库里没有 {src}。", "python3 -m p11.paper 可以重新生成（要 Chrome）。")
            shutil.copy(src, out)
            done.append(f"{SHEET_PDF[s]}    {SHEET_ZH[s]}")
    if a.format in ("html", "both"):
        src = "glyphsheet/index.html"
        if not os.path.exists(src):
            raise UserError(f"仓库里没有 {src}。")
        dst = os.path.join(out, "holograph_收集单_网页版.html")
        shutil.copy(src, dst)
        done.append("holograph_收集单_网页版.html    网页版，四套表都在里面，地址后面加 ?sheet=short_zh 等选表")
    note = os.path.join(out, "说明.txt")
    with open(note, "w", encoding="utf-8") as f:
        f.write("holograph 字迹收集单\n\n"
                "填好后，把结果交给建档的人，用 holograph profile --sheet <文件> --name <你的名字> 建你自己的字迹。\n"
                "你填的数据只用来做你自己的字迹：不进训练，不做评测，可以随时要求删除。\n\n"
                "三种填法（任选一种）：\n"
                "1. iPad 上写 PDF（效果最好）：在 GoodNotes、Notability 等应用里打开 PDF，直接写，再导出 PDF。\n"
                "2. 打印：打印 PDF，写完每页平放拍照或扫描。四个角的黑块都要拍进去，光线均匀；照片顺序随意。\n"
                "3. 网页：在平板浏览器里打开 holograph_收集单_网页版.html（地址后面加 ?sheet=short_zh、long_zh、"
                "short_en 或 long_en 选表，默认 short_zh），用笔写完点“下载我写的”，交出得到的 JSON 文件。\n\n"
                "表：\n" + "".join(f"  {s}：{SHEET_ZH[s]}\n" for s in SHEETS))
    print(f"收集单已拷到 {out}：")
    for x in done + ["说明.txt    给填单人看的说明"]:
        print("  " + x)


# ------------------------------------------------------------------ download

REPO = "Feynman724/holograph"
DATA_TAG = "data-v1"
DATA_FILE = "holograph-data-v1.tar.gz"


def _fetch(url, dst):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "holograph"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
        total, got, t0 = int(r.headers.get("Content-Length") or 0), 0, time.time()
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            if total:
                sys.stderr.write(f"\r  {got / 1e6:6.0f} / {total / 1e6:.0f} MB  {got / max(time.time() - t0, 1e-3) / 1e6:5.1f} MB/s")
    sys.stderr.write("\n")


def cmd_download(a, extra, cwd):
    """预设字迹（15 套）和符号字形 -> data/；只用预设写作业时，这是唯一要下载的东西"""
    import hashlib
    import tarfile
    import tempfile
    base = a.url or f"https://github.com/{REPO}/releases/download/{DATA_TAG}"
    tmp = tempfile.mkdtemp(prefix="holograph_")
    try:
        if a.file:
            tar = env.absolute(a.file, cwd)
            sums = None
        else:
            print(f"下载 {base}/{DATA_FILE}（约 210 MB）", flush=True)
            tar = os.path.join(tmp, DATA_FILE)
            try:
                _fetch(f"{base}/{DATA_FILE}", tar)
                _fetch(f"{base}/SHA256SUMS", os.path.join(tmp, "SHA256SUMS"))
            except Exception as e:
                raise UserError(f"下载失败：{e}",
                                f"可以在浏览器里打开 https://github.com/{REPO}/releases/tag/{DATA_TAG} 手动下载 "
                                f"{DATA_FILE}，再运行 holograph download --file <下载的文件>。")
            sums = open(os.path.join(tmp, "SHA256SUMS")).read()
        if sums:
            h = hashlib.sha256()
            with open(tar, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            want = next((ln.split()[0] for ln in sums.splitlines() if ln.strip().endswith(DATA_FILE)), None)
            if want and want != h.hexdigest():
                raise UserError("下载的文件校验不对（SHA-256 不符），可能没下完。", "重新运行 holograph download。")
        with tarfile.open(tar) as t:
            names = t.getnames()
            bad = [n for n in names if n.startswith("/") or ".." in n.split("/") or n.split("/")[0] != "data"]
            if bad:
                raise UserError(f"数据包里有不该有的路径：{bad[:3]}", "换一个来源重新下载。")
            if sys.version_info >= (3, 12):
                t.extractall(env.ROOT, filter="data")
            else:
                t.extractall(env.ROOT)
        n = len([p for p in env.presets() if p[2]])
        print(f"好了：{n} 套预设字迹已装到 {os.path.join(env.ROOT, 'data/p3')}。\n"
              f"试试：holograph render tests/courses/prob_zh.md --hand preset:neat --look pdf photo --out out/prob")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ main

def build_parser():
    ap = Parser(prog="holograph", description="把 Markdown / LaTeX 写的作业解答写成像手写的 PDF 或照片。",
                formatter_class=argparse.RawDescriptionHelpFormatter,
                epilog="上手：\n  holograph download                   # 第一次：下载预设字迹（约 210 MB）\n"
                       "  holograph hands                      # 看有哪些字迹\n"
                       "  holograph papers                     # 看有哪些纸\n"
                       "  holograph render 作业.md --hand preset:neat --look pdf photo --out out/作业\n\n"
                       "每个子命令加 -h 看详细选项。")
    ap.add_argument("--version", action="version", version=f"holograph {__version__}")
    sub = ap.add_subparsers(dest="cmd", metavar="命令", parser_class=Parser)
    render_parser(sub)
    batch_parser(sub)
    web_parser(sub)
    sub.add_parser("hands", help="列出预设字迹和本机的字迹档案").set_defaults(func=cmd_hands, debug=False)
    sub.add_parser("papers", help="列出纸张模板").set_defaults(func=cmd_papers, debug=False)
    profile_parser(sub)
    p = sub.add_parser("sheet", help="把字迹收集单（PDF 和网页版）拷到一个目录，方便发给别人")
    p.add_argument("--out", default="holograph_收集单", help="拷到哪个目录（默认 ./holograph_收集单）")
    p.add_argument("--which", nargs="+", choices=SHEETS + ["all"], help="哪几套表（默认全部）：" + " ".join(SHEETS))
    p.add_argument("--format", default="both", choices=["pdf", "html", "both"], help="PDF、网页版或都要（默认都要）")
    p.set_defaults(func=cmd_sheet, debug=False)
    p = sub.add_parser("download", help="下载预设字迹和符号字形（约 210 MB，第一次用之前运行一次）")
    p.add_argument("--file", help="已经下载好的数据包（离线安装）")
    p.add_argument("--url", help="从别的地址下载（镜像）；默认 GitHub Releases")
    p.set_defaults(func=cmd_download, debug=False)
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:                                    # 后面的原样传给 p3.write
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = build_parser()
    a = ap.parse_args(argv)
    if not getattr(a, "func", None):
        ap.print_help()
        return
    for k in ("engine", "no_calib"):                    # 只能从配置文件来的选项
        if not hasattr(a, k):
            setattr(a, k, None)
    cwd = os.getcwd()
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)       # fitz 的弃用提示
    try:
        env.setup()
        a.func(a, extra, cwd)
    except UserError as e:
        sys.stderr.write(f"\n出错：{e.msg}\n" + (f"怎么办：{e.hint}\n" if e.hint else ""))
        sys.exit(1)
    except KeyboardInterrupt:
        sys.stderr.write("\n已中断。\n")
        sys.exit(130)
    except SystemExit:
        raise
    except Exception as e:
        if a.debug:
            raise
        sys.stderr.write("\n" + explain(e) + "\n加 --debug 看完整的 Python 报错。\n")
        sys.exit(1)


def explain(e):
    """把常见的底层报错翻成中文"""
    s = f"{type(e).__name__}: {e}"
    if isinstance(e, FileNotFoundError):
        f = getattr(e, "filename", None) or str(e)
        return (f"出错：缺少文件 {f}。\n怎么办：data/ 下的预设字迹和符号字形用 holograph download 下载；"
                f"runs/、third_party/ 下的是建自己字迹才要的模型，见 docs/own-hand.md。")
    if isinstance(e, ModuleNotFoundError):
        m = e.name or ""
        pkg = {"fitz": "pymupdf", "pymupdf": "pymupdf", "cv2": "opencv-python-headless", "PIL": "pillow",
               "yaml": "pyyaml", "easydict": "easydict", "einops": "einops", "lmdb": "lmdb", "torch": "torch",
               "pypandoc": "pypandoc_binary", "fontTools": "fonttools", "scipy": "scipy",
               "matplotlib": "matplotlib", "tomli": "tomli"}.get(m.split(".")[0], m)
        gpu = " 生成新汉字和建档要用 PyTorch：pip install -e .[gpu]。" if m.startswith("torch") else ""
        return f"出错：缺少 Python 包 {m}。\n怎么办：pip install {pkg}。{gpu}"
    low = s.lower()
    if "cuda" in low and ("out of memory" in low or "oom" in low):
        return "出错：GPU 显存不够。\n怎么办：换一张空闲的卡（CUDA_VISIBLE_DEVICES=1），或者先关掉别的程序。"
    if "cuda" in low or "nvidia" in low:
        return f"出错：GPU 不可用（{s[:200]}）。\n怎么办：没有 GPU 时用预设字迹；建档和生成新字要在有 GPU 的机器上。"
    if "xelatex" in low:
        return f"出错：{s[:300]}\n怎么办：装 TeX Live / MacTeX，或者设 FN_TEXBIN=<xelatex 所在目录>。"
    if "pandoc" in low:
        return f"出错：{s[:300]}\n怎么办：pip install pypandoc_binary，或者设 FN_PANDOC=<pandoc 路径>。"
    if isinstance(e, MemoryError):
        return "出错：内存不够。\n怎么办：用 --pages 先少写几页。"
    return f"出错：{s[:500]}"


if __name__ == "__main__":
    main()
