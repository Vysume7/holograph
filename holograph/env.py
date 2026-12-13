"""运行环境：仓库根目录、模型权重和数据的位置、外部程序（xelatex、pandoc）和 GPU 的检查。

仓库里的模块都用相对路径（data/...、runs/...），所以 setup() 会把工作目录切到仓库根目录。
根目录默认是这个包的上一级（pip install -e . 的情况）；也可以用环境变量 HOLOGRAPH_HOME 指定。
"""
import glob
import os
import sys

PKG = os.path.dirname(os.path.abspath(__file__))


class UserError(Exception):
    """给用户看的错误：一句中文说明，加一句怎么办。"""

    def __init__(self, msg, hint=None):
        super().__init__(msg)
        self.msg, self.hint = msg, hint


def find_root():
    for d in (os.environ.get("HOLOGRAPH_HOME"), os.environ.get("FORMULANET_HOME"), os.path.dirname(PKG), os.getcwd()):
        if d and os.path.isdir(os.path.join(d, "p3")) and os.path.isdir(os.path.join(d, "p1")):
            return os.path.abspath(d)
    raise UserError("找不到 holograph 仓库（应有 p1/、p3/ 等目录）。",
                    "在仓库里运行，或者设环境变量 HOLOGRAPH_HOME=<仓库路径>。")


ROOT = None


def setup():
    """切到仓库根目录，设好 SDT 代码位置（FN_SDT），把根目录放进 sys.path。"""
    global ROOT
    ROOT = find_root()
    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    if not os.environ.get("FN_SDT") and os.path.isdir(os.path.join(ROOT, "third_party/sdt")):
        os.environ["FN_SDT"] = os.path.join(ROOT, "third_party/sdt")
    return ROOT


def absolute(path, cwd):
    """用户给的路径（相对于他运行命令的目录）-> 绝对路径"""
    if path is None:
        return None
    path = os.path.expanduser(path)
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(cwd, path))


# ------------------------------------------------------------------ 权重和数据
# 写字（预设或档案）都要的数据，和 p3.write.Profile、p2.demo.load_mw 读的一致
RENDER_DATA = [
    ("data/p1/cjk_307_t045.pkl", "SDT 生成的汉字（默认字库）"),
    ("data/p1/mw_symbols.pkl", "公式符号字形（MathWriting 派生）"),
    ("data/p1/mw_symbols_sel.pkl", "公式符号字形（挑选过的）"),
    (("data/p7/mw_symbols_clean.pkl", "data/p1/mw_symbols_all.pkl"), "符号兜底字形（MathWriting 派生）"),
]
# 生成新汉字、建档才要的（GPU）
SDT_ZH = "model_zoo/Chinese/checkpoint-iter199999.pth"          # 相对 FN_SDT
GEN_DATA = [
    (("data/sdt/CASIA_CHINESE/Chinese_content.pkl",
      "data/casia_zh_full/home/mdisk/daigang/StyleWriting/data/CASIA_CHINESE/Chinese_content.pkl"),
     "SDT 汉字内容图（SDT 作者发布的数据包）"),
    ("runs/b2/recog.pt", "汉字识别器（筛掉生成坏了的字）"),
]
PROFILE_DATA = GEN_DATA + [
    ("data/sdt_en/checkpoint-iter91999.pth", "SDT 英文模型（按本人字母生成英文）"),
    ("runs/b2/recog_eval.pt", "评测用汉字识别器（从作业里收字）"),
]


def sdt_dir():
    return os.environ.get("FN_SDT") or os.path.join(ROOT or ".", "third_party/sdt")


def missing_files(items):
    out = []
    for p, what in items:
        alts = p if isinstance(p, tuple) else (p,)
        if not any(os.path.exists(a) for a in alts):
            out.append((alts[0], what))
    return out


def need_files(items, purpose):
    miss = missing_files(items)
    if miss:
        lines = "\n".join(f"  {p}    {w}" for p, w in miss)
        raise UserError(f"{purpose}缺少下面这些数据或权重文件：\n{lines}",
                        "预设字迹和符号字形：运行 holograph download。建自己字迹要的模型：见 docs/own-hand.md。")


def need_sdt():
    d = sdt_dir()
    ck = os.path.join(d, SDT_ZH)
    if not os.path.exists(os.path.join(d, "models")) or not os.path.exists(ck):
        raise UserError(f"找不到 SDT 的代码或汉字权重（应在 {d}/models 和 {ck}）。",
                        "把 SDT 代码和权重放到 third_party/sdt，或者设环境变量 FN_SDT=<SDT 目录>。")


# ------------------------------------------------------------------ 外部程序和 GPU

def check_tex():
    try:
        from p6.texmath import texbin
        texbin()
    except Exception:
        raise UserError("找不到 xelatex：公式要用 XeLaTeX 排版。",
                        "装 TeX Live 或 MacTeX（需要 xelatex、amsmath、mhchem、physics、siunitx 等常见宏包），"
                        "或者设环境变量 FN_TEXBIN=<xelatex 所在目录>。")


def check_pandoc():
    try:
        from p6.doc import pandoc_bin
        pandoc_bin()
    except Exception:
        raise UserError("找不到 pandoc：Markdown 和 .tex 都要先由 pandoc 读入。",
                        "pip install pypandoc_binary（自带 pandoc），或者装 pandoc，或者设 FN_PANDOC=<pandoc 路径>。")


_gpu = None


def gpu_ok():
    """有没有能用的 GPU（CUDA 或 Apple Silicon MPS；没装 torch 也算没有）"""
    global _gpu
    if _gpu is None:
        try:
            import torch
            mps = getattr(torch.backends, "mps", None)
            _gpu = bool(torch.cuda.is_available() or (mps is not None and mps.is_available()))
        except Exception:
            _gpu = False
    return _gpu


def need_gpu(what):
    if not gpu_ok():
        raise UserError(f"{what}需要 NVIDIA GPU (CUDA) 或 Apple Silicon (MPS) 版本的 PyTorch，这台机器上没有可用的 GPU。",
                        "没有 GPU 也能用预设字迹写作业（holograph hands 列出预设）；"
                        "建自己的字迹请在有 GPU 的机器上运行。")


# ------------------------------------------------------------------ 字迹和纸张

PRESETS = {
    "neat": "工整", "hurried": "潦草", "round": "圆润", "tall": "瘦长", "wide": "扁宽", "slanted": "右斜",
    "cursive": "连笔", "upright": "方正", "big": "字大", "small": "字小",
    "neat_slim": "工整清秀", "neat_round": "工整圆润", "neat_slant": "工整右斜", "neat_square": "工整楷正",
    "neatest": "最工整",
}


def profile_ready(d):
    return os.path.exists(os.path.join(d, "kit.pkl")) and os.path.exists(os.path.join(d, "gen.pkl"))


def presets():
    """[(名字, 中文说明, 是否已装好)]"""
    names = list(PRESETS)
    for d in sorted(glob.glob("data/p3/preset_*")):
        n = os.path.basename(d)[len("preset_"):]
        if n not in names:
            names.append(n)
    return [(n, PRESETS.get(n, ""), profile_ready(f"data/p3/preset_{n}")) for n in names]


# 档案目录里不是字迹档案的东西
_NOT_PROFILES = {"export", "en_only"}


def profiles():
    """本机已有的自己的字迹档案：[(名字, 有无 calib.json, 来源说明)]"""
    out = []
    for d in sorted(glob.glob("data/p3/*/")):
        n = os.path.basename(d.rstrip("/"))
        if n.startswith("preset_") or n in _NOT_PROFILES or not profile_ready(d):
            continue
        src = "收集单" if os.path.exists(os.path.join(d, "sheet_profile.json")) else \
            "作业 PDF" if os.path.exists(os.path.join(d, "source.txt")) else ""
        out.append((n, os.path.exists(os.path.join(d, "calib.json")), src))
    return out


def resolve_hand(hand):
    """--hand 的值 -> p3.write 的 --name（preset_<名字> 或档案名）"""
    h = hand.strip()
    if h.startswith("preset:") or h.startswith("预设:"):
        n = h.split(":", 1)[1]
        if not profile_ready(f"data/p3/preset_{n}"):
            known = [p for p, _, ok in presets() if ok]
            raise UserError(f"没有预设字迹 “{n}”。",
                            ("可用的预设：" + " ".join(known) if known else
                             "本机还没有预设字迹：先运行 holograph download。")
                            + "  完整列表：holograph hands")
        return f"preset_{n}"
    if profile_ready(f"data/p3/{h}") and not h.startswith("preset_"):
        return h
    if profile_ready(f"data/p3/preset_{h}"):                # 直接写预设名也行
        return f"preset_{h}"
    if h.startswith("preset_") and profile_ready(f"data/p3/{h}"):
        return h
    have = [n for n, _, _ in profiles()]
    if os.path.isdir(f"data/p3/{h}"):
        msg = f"字迹档案 “{h}” 还没建完（data/p3/{h} 里缺 kit.pkl 或 gen.pkl）。"
        hint = "重新运行 holograph profile ... --name " + h
    else:
        msg = f"找不到字迹 “{h}”：既不是预设，也没有这个名字的档案。"
        hint = "预设写成 preset:neat 这样；自己的档案用 holograph profile 建。"
    if have:
        hint += "  本机的档案：" + " ".join(have[:8]) + (f" 等 {len(have)} 个" if len(have) > 8 else "")
    hint += "  完整列表：holograph hands"
    raise UserError(msg, hint)


PAPER_ZH = {
    "ruled_cream": "米黄横线，两栏（iPad 笔记模板）", "ruled_blue": "白底蓝横线，红边线（练习本）",
    "grid": "5 mm 方格", "blank": "空白（按本人行距，看不见的行）", "blank_white": "空白白纸",
    "ruled_wide": "宽横线 8.7 mm", "ruled_medium": "中横线 7.1 mm", "ruled_narrow": "窄横线 6 mm",
    "ruled_margin": "蓝横线带红边线", "ruled_gray_ipad": "灰横线（iPad 模板）", "ruled_kraft": "牛皮纸横线",
    "ruled_pastel_blue": "浅蓝底横线", "ruled_pastel_green": "浅绿底横线", "grid4": "4 mm 方格",
    "grid5_blue": "5 mm 蓝方格", "dots5": "5 mm 点阵", "graph_mm": "毫米坐标纸", "engineering": "工程纸（绿底方格）",
    "cornell": "康奈尔笔记", "legal_yellow": "黄色法律便笺", "two_column": "两栏横线", "answer_sheet": "答题纸（带姓名学号栏）",
    "lab_report": "实验报告纸", "exercise_book": "作业本（带“第 次作业”栏）", "scratch": "草稿纸（无线）",
    "university_hw": "高校通用作业纸", "uni_lab_grid": "方格实验报告纸",
    "exam_paper": "大学答题纸（带密封线）", "looseleaf_b5": "活页横线本",
    "dark_ruled": "深色横线（只能出 iPad/PDF）", "dark_dots": "深色点阵（只能出 iPad/PDF）",
}
PAPER_ALIAS = {
    "grid5": "grid5_blue", "dots": "dots5", "ruled": "ruled_medium", "white": "blank_white",
    "hw": "university_hw", "exam": "exam_paper", "looseleaf": "looseleaf_b5", "lab_grid": "uni_lab_grid",
}


def papers():
    """[(名字, 中文说明, 只能在屏幕上)]"""
    from p1.page import PAPERS
    out = [(n, PAPER_ZH.get(n, ""), bool(s.get("screen_only"))) for n, s in PAPERS.items()]
    if "blank" not in PAPERS:
        out.append(("blank", PAPER_ZH["blank"], False))
    return out


def resolve_paper(name):
    n = PAPER_ALIAS.get(name, name)
    names = [p for p, _, _ in papers()]
    if n not in names:
        import difflib
        near = difflib.get_close_matches(n, names, n=3)
        raise UserError(f"没有纸张 “{name}”。",
                        ("是不是：" + " ".join(near) + "？  " if near else "") + "全部纸张：holograph papers")
    return n
