"""holograph 本地网页界面（仅使用 Python 标准库，零额外依赖）。"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
import webbrowser

from holograph import env
from holograph.cli import (
    DEFORMS,
    DESKS,
    DESK_ALIAS,
    INKS,
    LIGHTS,
    LOOKS,
    PENS,
    STOCKS,
    STRIKE_STYLES,
)
from holograph.env import UserError

_SESSION_RE = re.compile(r"^[0-9a-f]{32}$")
_MAX_BODY_BYTES = 2 * 1024 * 1024
_MIME_TYPES = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}
_WEB_LOOKS = ["pdf", "ipad", "photo", "scanapp", "scan"]


def _build_options():
    env.setup()
    hands = []
    for n, zh, ok in env.presets():
        hands.append({
            "value": f"preset:{n}",
            "name": n,
            "kind": "preset",
            "description": zh,
            "available": ok,
            "label": f"preset:{n} — {zh}" if ok else f"preset:{n} — {zh}（未下载）",
        })
    for n, calib, src in env.profiles():
        desc = f"个人档案（来自{src}）" if src else "个人档案"
        if not calib:
            desc += "（未校准）"
        hands.append({
            "value": n,
            "name": n,
            "kind": "profile",
            "description": desc,
            "available": True,
            "calibrated": calib,
            "label": f"{n} — {desc}",
        })
    papers = [
        {
            "value": n,
            "name": n,
            "description": zh,
            "screen_only": screen,
            "label": f"{n} — {zh}" if zh else n,
        }
        for n, zh, screen in env.papers()
    ]
    return {
        "hands": hands,
        "papers": papers,
        "pens": list(PENS),
        "inks": list(INKS),
        "desks": list(DESKS),
        "lights": list(LIGHTS),
        "looks": list(_WEB_LOOKS),
        "strike_styles": list(STRIKE_STYLES),
        "stocks": list(STOCKS),
        "deforms": list(DEFORMS),
        "figure_styles": ["freehand", "ruler"],
        "scan_modes": ["color", "gray", "bw"],
    }


def _parse_float(val, name, lo=None, hi=None):
    if val is None or val == "":
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        raise UserError(f"{name} 必须是数字。", f"收到：{val!r}")
    if lo is not None and num < lo:
        raise UserError(f"{name} 不能小于 {lo}。")
    if hi is not None and num > hi:
        raise UserError(f"{name} 不能大于 {hi}。")
    return num


def _parse_int(val, name, lo=None):
    if val is None or val == "":
        return None
    try:
        num = int(val)
    except (TypeError, ValueError):
        raise UserError(f"{name} 必须是整数。", f"收到：{val!r}")
    if lo is not None and num < lo:
        raise UserError(f"{name} 不能小于 {lo}。")
    return num


def _validate_render_payload(payload):
    if not isinstance(payload, dict):
        raise UserError("请求体必须是 JSON 对象。")
    text = payload.get("text") if payload.get("text") is not None else payload.get("content")
    if not isinstance(text, str) or not text.strip():
        raise UserError("作业内容不能为空。", "请在编辑器里输入 Markdown 或 LaTeX 内容。")

    ext = str(payload.get("ext") or ".md").strip().lower()
    if ext in ("md", "markdown"):
        ext = ".md"
    elif ext == "tex":
        ext = ".tex"
    if ext not in (".md", ".tex"):
        raise UserError(f"不支持的文件格式：{ext}", "仅支持 .md 或 .tex。")

    env.setup()
    hand_raw = payload.get("hand")
    if not hand_raw or not str(hand_raw).strip():
        raise UserError("没有选择字迹。", "请选择一个预设字迹或本机档案。")
    hand_name = env.resolve_hand(str(hand_raw))
    paper = env.resolve_paper(str(payload.get("paper") or "ruled_cream"))

    look_raw = payload.get("look") if payload.get("look") is not None else payload.get("looks")
    if look_raw is None:
        looks = ["ipad", "pdf"]
    elif isinstance(look_raw, str):
        looks = look_raw.split()
    elif isinstance(look_raw, list):
        looks = [str(x).strip() for x in look_raw if str(x).strip()]
    else:
        raise UserError("look 参数格式不对。", "应为数组，如 [\"ipad\", \"pdf\"]。")
    if not looks:
        raise UserError("至少选择一种输出样子。", "可选：" + " ".join(LOOKS))
    bad_looks = [l for l in looks if l not in LOOKS]
    if bad_looks:
        raise UserError(f"不认识的样子：{' '.join(bad_looks)}", "可选：" + " ".join(LOOKS))

    pen = payload.get("pen") or None
    ink = payload.get("ink") or None
    if pen is not None:
        pen = str(pen).strip() or None
    if pen and "-" in pen and pen.split("-", 1)[0] in PENS:
        pen, ink2 = pen.split("-", 1)
        ink = ink or ink2
    if pen and pen not in PENS:
        raise UserError(f"不认识的笔：{pen}", "可选：" + " ".join(PENS))
    if ink is not None:
        ink = str(ink).strip() or None
    if ink:
        if ink.startswith("#") and len(ink) == 7:
            ink = ",".join(str(int(ink[i:i + 2], 16)) for i in (1, 3, 5))
        if "," in ink:
            if len(ink.split(",")) != 3 or not all(v.strip().isdigit() for v in ink.split(",")):
                raise UserError(f"墨色 {ink} 看不懂。", "写成 blue、30,44,110 或 #1e2c6e。")
        elif ink not in INKS:
            raise UserError(f"不认识的墨色：{ink}", "可选：" + " ".join(INKS) + "，或 r,g,b，或 #rrggbb")

    desk_raw = payload.get("desk") or payload.get("background") or None
    desk = DESK_ALIAS.get(desk_raw, desk_raw) if desk_raw else None
    stock = payload.get("stock") or None
    deform = payload.get("deform") or None
    light = payload.get("light") or None
    scan_mode = payload.get("scan_mode") or None
    figure_style = payload.get("figure_style") or None
    strike_style = payload.get("strike_style") or None

    for val, opts, what in (
        (desk, DESKS, "桌面背景"),
        (stock, STOCKS, "纸的种类"),
        (deform, DEFORMS, "纸的变形"),
        (light, LIGHTS, "光照"),
        (scan_mode, ["color", "gray", "bw"], "扫描滤镜"),
        (figure_style, ["freehand", "ruler"], "图的画法"),
        (strike_style, STRIKE_STYLES, "划掉样式"),
    ):
        if val and val not in opts:
            raise UserError(f"不认识的{what}：{val}", "可选：" + " ".join(opts))

    pen_width = _parse_float(payload.get("pen_width"), "笔粗细", lo=0.1, hi=5.0)
    messy = _parse_float(payload.get("messy"), "潦草程度", lo=0.0, hi=3.0)
    messy_text = _parse_float(payload.get("messy_text"), "文字潦草程度", lo=0.0, hi=3.0)
    messy_math = _parse_float(payload.get("messy_math"), "公式潦草程度", lo=0.0, hi=3.0)
    strikeouts = _parse_float(payload.get("strikeouts"), "划掉比例", lo=0.0, hi=1.0)
    figure_wobble = _parse_float(payload.get("figure_wobble"), "手绘图抖动", lo=0.1, hi=5.0)
    pages = _parse_int(payload.get("pages"), "页数限制", lo=1)
    seed = _parse_int(payload.get("seed"), "随机种子")
    header = payload.get("header")
    if header is not None:
        header = str(header)
        if not header.strip():
            header = None
    page_numbers = bool(payload.get("page_numbers"))

    extra_opts = []
    for opt, val in (
        ("--pen", pen),
        ("--ink", ink),
        ("--pen-width", pen_width),
        ("--background", desk),
        ("--stock", stock),
        ("--deform", deform),
        ("--light", light),
        ("--scan-mode", scan_mode),
        ("--messy", messy),
        ("--messy-text", messy_text),
        ("--messy-math", messy_math),
        ("--header", header),
        ("--strikeouts", strikeouts),
        ("--strike-style", strike_style),
        ("--figure-style", figure_style),
        ("--figure-wobble", figure_wobble),
        ("--pages", pages),
        ("--seed", seed),
    ):
        if val is not None:
            extra_opts += [opt, str(val)]
    if page_numbers:
        extra_opts.append("--page-numbers")

    return text, ext, hand_name, paper, looks, extra_opts


def _summarize_write_failure(stdout, stderr):
    combined = ((stderr or "") + "\n" + (stdout or "")).strip()
    low = combined.lower()
    if "xelatex" in low:
        return "XeLaTeX 排版失败。", "请确认已安装 XeLaTeX（TeX Live / MacTeX），或设置 FN_TEXBIN。"
    if "pandoc" in low:
        return "Pandoc 解析文档失败。", "请确认已安装 pandoc / pypandoc_binary，或检查输入语法。"
    if "cuda" in low or "nvidia" in low:
        return "该文本包含当前字迹缺失的汉字，且本机没有可用 GPU 生成新字。", "请换用已覆盖这些字的预设，或在有 GPU 的机器上运行。"
    if "filenotfounderror" in low or "no such file" in low:
        return "缺少运行所需的权重或数据文件。", "请先运行 holograph download 下载预设字迹与符号数据。"
    lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
    tail = lines[-1][:300] if lines else "p3.write 返回非零退出码。"
    return f"生成失败：{tail}", "请检查输入内容、选项或服务端控制台输出。"


class HolographWebServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, RequestHandlerClass, session_root=None):
        self.session_root = session_root or tempfile.mkdtemp(prefix="holograph_web_")
        super().__init__(server_address, RequestHandlerClass)

    def server_close(self):
        try:
            super().server_close()
        finally:
            shutil.rmtree(self.session_root, ignore_errors=True)


class HolographHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Keep stdout/stderr clean unless debugging; standard server logs suppressed cleanly
        pass

    def _send_bytes(self, status, content_type, data, extra_headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _send_error_json(self, status, error, hint=None):
        payload = {"error": error}
        if hint:
            payload["hint"] = hint
        self._send_json(status, payload)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/":
            self._send_bytes(200, "text/html; charset=utf-8", _INDEX_HTML.encode("utf-8"))
            return

        if path == "/api/options":
            try:
                self._send_json(200, _build_options())
            except UserError as e:
                self._send_error_json(500, e.msg, e.hint)
            except Exception as e:
                self._send_error_json(500, f"读取选项失败：{e}")
            return

        if path.startswith("/api/file/"):
            self._handle_file(path[len("/api/file/"):], parsed.query)
            return

        self._send_error_json(404, "找不到该接口。")

    def _handle_file(self, rest, query):
        parts = rest.split("/", 1)
        if len(parts) != 2:
            self._send_error_json(400, "文件路径格式不正确。")
            return
        session_id, raw_name = parts
        if not _SESSION_RE.fullmatch(session_id):
            self._send_error_json(400, "无效的 session_id。")
            return
        filename = urllib.parse.unquote(raw_name)
        if (
            not filename
            or filename in (".", "..")
            or "/" in filename
            or "\\" in filename
            or "\x00" in filename
            or ".." in filename
            or os.path.basename(filename) != filename
        ):
            self._send_error_json(400, "非法的输出文件名。")
            return
        ext = os.path.splitext(filename)[1].lower()
        mime = _MIME_TYPES.get(ext)
        if not mime:
            self._send_error_json(400, "只能读取生成的 PDF 或图片文件。")
            return

        session_dir = os.path.realpath(os.path.join(self.server.session_root, session_id))
        file_path = os.path.realpath(os.path.join(session_dir, filename))
        if not file_path.startswith(session_dir + os.sep):
            self._send_error_json(403, "路径越界。")
            return
        if not os.path.isfile(file_path):
            self._send_error_json(404, f"找不到文件 {filename}。")
            return

        qs = urllib.parse.parse_qs(query)
        force_dl = qs.get("download", ["0"])[0] == "1"
        disp = "attachment" if (force_dl or ext == ".pdf") else "inline"
        safe_ascii = filename.replace('"', "")
        with open(file_path, "rb") as f:
            data = f.read()
        self._send_bytes(
            200,
            mime,
            data,
            extra_headers={"Content-Disposition": f'{disp}; filename="{safe_ascii}"'},
        )

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/render":
            self._send_error_json(404, "找不到该接口。")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error_json(400, "无效的 Content-Length。")
            return
        if length <= 0:
            self._send_error_json(400, "请求体为空。", "请发送 JSON 参数。")
            return
        if length > _MAX_BODY_BYTES:
            self._send_error_json(413, "请求内容过大。", "单次作业文本请控制在 2 MB 以内。")
            return

        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._send_error_json(400, f"JSON 解析失败：{e}")
            return

        try:
            text, ext, hand_name, paper, looks, extra_opts = _validate_render_payload(payload)
        except UserError as e:
            self._send_error_json(400, e.msg, e.hint)
            return
        except Exception as e:
            self._send_error_json(400, f"参数校验失败：{e}")
            return

        session_id = uuid.uuid4().hex
        session_dir = os.path.join(self.server.session_root, session_id)
        os.makedirs(session_dir, exist_ok=True)
        input_path = os.path.join(session_dir, f"input{ext}")
        out_prefix = os.path.join(session_dir, "output")
        with open(input_path, "w", encoding="utf-8") as f:
            f.write(text)

        cmd = [
            sys.executable,
            "-m",
            "p3.write",
            "--name",
            hand_name,
            "--md",
            input_path,
            "--paper",
            paper,
            "--look",
            *looks,
            "--out",
            out_prefix,
            *extra_opts,
        ]
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, cwd=env.ROOT, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            self._send_error_json(504, "渲染超时（超过 300 秒）。", "请减少页数或去掉耗时较长的照片特效后重试。")
            return
        except Exception as e:
            self._send_error_json(500, f"启动渲染进程失败：{e}")
            return
        elapsed = round(time.time() - t0, 2)

        if proc.returncode != 0:
            err, hint = _summarize_write_failure(proc.stdout, proc.stderr)
            self._send_error_json(500, err, hint)
            return

        files = []
        for fname in sorted(os.listdir(session_dir)):
            ext_f = os.path.splitext(fname)[1].lower()
            if ext_f not in _MIME_TYPES:
                continue
            fpath = os.path.join(session_dir, fname)
            if not os.path.isfile(fpath):
                continue
            files.append({
                "name": fname,
                "url": f"/api/file/{session_id}/{urllib.parse.quote(fname)}",
                "is_image": ext_f in (".png", ".jpg", ".jpeg"),
                "size": os.path.getsize(fpath),
            })

        if not files:
            self._send_error_json(500, "渲染完成但未找到输出文件。", "请检查输入文档是否包含可排版内容。")
            return

        self._send_json(200, {
            "session_id": session_id,
            "files": files,
            "elapsed": elapsed,
        })


def make_server(host="127.0.0.1", port=7860):
    """创建并绑定本地 HTTP 服务（port=0 时分配临时端口）。"""
    env.setup()
    return HolographWebServer((host, port), HolographHandler)


def serve(host="127.0.0.1", port=7860, open_browser=True):
    """启动本地 Web UI 服务并阻塞直到 Ctrl+C。"""
    srv = make_server(host=host, port=port)
    actual_host, actual_port = srv.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    print(f"holograph 网页界面已启动：{url}\n按 Ctrl+C 停止。", flush=True)
    if open_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止网页服务。", flush=True)
    finally:
        srv.server_close()


_INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>holograph · 手写作业工作台</title>
<style>
  :root {
    --bg: #f6f5f1;
    --card: #ffffff;
    --border: #e2dfd7;
    --text: #22201c;
    --muted: #6f6a60;
    --accent: #2558b8;
    --accent-hover: #1d4696;
    --danger-bg: #fff2f0;
    --danger-bd: #ffccc7;
    --danger-tx: #a8071a;
    --radius: 10px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }
  header h1 {
    margin: 0;
    font-size: 18px;
    font-weight: 650;
    letter-spacing: -0.01em;
  }
  header .sub {
    color: var(--muted);
    font-size: 13px;
  }
  main {
    max-width: 1440px;
    margin: 0 auto;
    padding: 16px;
    display: grid;
    grid-template-columns: minmax(340px, 1.05fr) minmax(340px, 0.95fr);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 920px) {
    main { grid-template-columns: 1fr; }
  }
  .panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
  }
  .toolbar .spacer { flex: 1; }
  .btn {
    border: 1px solid var(--border);
    background: #faf9f6;
    color: var(--text);
    border-radius: 7px;
    padding: 6px 12px;
    font-size: 13px;
    cursor: pointer;
    text-decoration: none;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .btn:hover { background: #efede6; }
  .btn-primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
    font-weight: 600;
    padding: 9px 18px;
    font-size: 14px;
  }
  .btn-primary:hover { background: var(--accent-hover); }
  .btn-primary:disabled { opacity: 0.6; cursor: not-allowed; }
  .drop-wrap {
    position: relative;
  }
  .drop-wrap.dragover textarea {
    border-color: var(--accent);
    background: #f3f7ff;
  }
  textarea {
    width: 100%;
    min-height: 270px;
    resize: vertical;
    padding: 12px;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13.5px;
    line-height: 1.55;
    color: var(--text);
    background: #fcfcfa;
  }
  textarea:focus { outline: 2px solid rgba(37, 88, 184, 0.2); border-color: var(--accent); }
  .grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px 12px;
    margin-top: 14px;
  }
  @media (max-width: 540px) {
    .grid { grid-template-columns: 1fr; }
  }
  .field {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .field.full { grid-column: 1 / -1; }
  label {
    font-size: 12.5px;
    color: var(--muted);
    font-weight: 500;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  label .val {
    color: var(--text);
    font-variant-numeric: tabular-nums;
    font-weight: 600;
  }
  select, input[type="text"] {
    width: 100%;
    padding: 7px 9px;
    border: 1px solid var(--border);
    border-radius: 7px;
    font-size: 13px;
    background: #fff;
    color: var(--text);
  }
  input[type="range"] { width: 100%; accent-color: var(--accent); }
  .checks {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 14px;
    padding: 6px 2px;
  }
  .check-item {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 13px;
    color: var(--text);
    cursor: pointer;
  }
  .actions {
    margin-top: 16px;
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  .status {
    font-size: 13px;
    color: var(--muted);
  }
  .error-box {
    margin-top: 12px;
    padding: 10px 12px;
    border-radius: 8px;
    background: var(--danger-bg);
    border: 1px solid var(--danger-bd);
    color: var(--danger-tx);
    font-size: 13px;
    display: none;
  }
  .error-box .hint {
    margin-top: 4px;
    color: #5c3c3c;
  }
  .downloads {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
  }
  .preview-list {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .preview-card {
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    background: #faf9f6;
  }
  .preview-card .cap {
    padding: 6px 10px;
    font-size: 12px;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
  }
  .preview-card img {
    display: block;
    width: 100%;
    height: auto;
    background: #eee;
  }
  .empty {
    padding: 48px 16px;
    text-align: center;
    color: var(--muted);
    font-size: 14px;
    border: 1px dashed var(--border);
    border-radius: 8px;
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>holograph 手写作业工作台</h1>
    <div class="sub">支持 Markdown + LaTeX 公式与 .tex，可在本机浏览器直接生成并预览手写 PDF / 照片</div>
  </div>
  <div class="sub" id="optStatus">正在加载选项…</div>
</header>

<main>
  <section class="panel">
    <div class="toolbar">
      <button type="button" class="btn" id="sampleBtn">载入示例</button>
      <label class="btn" style="margin:0;color:var(--text);">
        上传 .md / .tex
        <input type="file" id="fileInput" accept=".md,.markdown,.tex" style="display:none">
      </label>
      <div class="spacer"></div>
      <select id="extSelect" style="width:auto;" aria-label="文档格式">
        <option value=".md">Markdown (.md)</option>
        <option value=".tex">LaTeX (.tex)</option>
      </select>
    </div>

    <div class="drop-wrap" id="dropWrap">
      <textarea id="editor" placeholder="在此输入 Markdown（含 $...$ / $$...$$ 公式）或 LaTeX，也可以直接把 .md / .tex 文件拖进来…"></textarea>
    </div>

    <div class="grid">
      <div class="field">
        <label for="handSelect">字迹</label>
        <select id="handSelect"></select>
      </div>
      <div class="field">
        <label for="paperSelect">纸张模板</label>
        <select id="paperSelect"></select>
      </div>

      <div class="field">
        <label for="penSelect">笔类型</label>
        <select id="penSelect"></select>
      </div>
      <div class="field">
        <label for="inkSelect">墨色</label>
        <select id="inkSelect"></select>
      </div>

      <div class="field full">
        <label>输出样子（可多选）</label>
        <div class="checks" id="looksGroup"></div>
      </div>

      <div class="field">
        <label for="deskSelect">桌面背景（照片模式）</label>
        <select id="deskSelect"></select>
      </div>
      <div class="field">
        <label for="lightSelect">光照（照片模式）</label>
        <select id="lightSelect"></select>
      </div>

      <div class="field">
        <label for="messyRange">潦草程度 <span class="val" id="messyVal">1.0</span></label>
        <input type="range" id="messyRange" min="0" max="3" step="0.1" value="1">
      </div>
      <div class="field">
        <label for="strikeRange">划掉比例 <span class="val" id="strikeVal">0</span></label>
        <input type="range" id="strikeRange" min="0" max="0.1" step="0.005" value="0">
      </div>

      <div class="field">
        <label for="strikeStyleSelect">划掉样式</label>
        <select id="strikeStyleSelect"></select>
      </div>
      <div class="field">
        <label for="figureStyleSelect">配图画法</label>
        <select id="figureStyleSelect"></select>
      </div>

      <div class="field">
        <label for="wobbleRange">手绘图抖动 <span class="val" id="wobbleVal">1.0</span></label>
        <input type="range" id="wobbleRange" min="0.2" max="2.0" step="0.1" value="1.0">
      </div>
      <div class="field">
        <label for="headerInput">首页表头（可选）</label>
        <input type="text" id="headerInput" placeholder="例如：张三 2023010101 大学物理">
      </div>

      <div class="field full">
        <label class="check-item" style="font-size:13px;">
          <input type="checkbox" id="pageNumbersChk">
          每页底部显示页码
        </label>
      </div>
    </div>

    <div class="actions">
      <button type="button" class="btn btn-primary" id="renderBtn">开始生成手写</button>
      <span class="status" id="renderStatus">准备就绪</span>
    </div>
    <div class="error-box" id="errorBox">
      <div id="errorMsg"></div>
      <div class="hint" id="errorHint"></div>
    </div>
  </section>

  <section class="panel">
    <div class="toolbar" style="margin-bottom:12px;">
      <strong style="font-size:15px;">预览与下载</strong>
      <div class="spacer"></div>
      <span class="status" id="previewMeta"></span>
    </div>
    <div class="downloads" id="downloads"></div>
    <div id="previewArea" class="preview-list">
      <div class="empty">点击左侧「开始生成手写」，生成的 PDF 下载按钮与页面预览图会显示在这里。</div>
    </div>
  </section>
</main>

<script>
const SAMPLE_MD = `# 第三章 习题解答

1. 设随机变量 $X \\sim N(\\mu, \\sigma^2)$，求 $Y = e^X$ 的概率密度函数。

解：当 $y \\le 0$ 时，$f_Y(y) = 0$。当 $y > 0$ 时，分布函数为
$$F_Y(y) = P(e^X \\le y) = P(X \\le \\ln y) = \\Phi\\!\\left(\\frac{\\ln y - \\mu}{\\sigma}\\right)$$
两边对 $y$ 求导，得
$$f_Y(y) = \\frac{1}{\\sqrt{2\\pi}\\,\\sigma y}\\exp\\!\\left(-\\frac{(\\ln y - \\mu)^2}{2\\sigma^2}\\right), \\quad y > 0.$$
`;

const LOOK_LABELS = {
  pdf: "pdf（矢量 PDF）",
  ipad: "ipad（高清 PNG）",
  photo: "photo（手机照片）",
  scanapp: "scanapp（扫描 App）",
  scan: "scan（扫描件）",
};

const PEN_LABELS = {
  gel: "gel（中性笔）",
  ballpoint: "ballpoint（圆珠笔）",
  fountain: "fountain（钢笔）",
  pencil: "pencil（铅笔）",
};

const el = (id) => document.getElementById(id);

function fillSelect(select, items, { allowEmpty = false, emptyLabel = "默认", defaultVal = "" } = {}) {
  select.innerHTML = "";
  if (allowEmpty) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = emptyLabel;
    select.appendChild(opt);
  }
  for (const item of items) {
    const opt = document.createElement("option");
    if (typeof item === "string") {
      opt.value = item;
      opt.textContent = item;
    } else {
      opt.value = item.value;
      opt.textContent = item.label || item.value;
      if (item.available === false) opt.disabled = true;
    }
    select.appendChild(opt);
  }
  if (defaultVal) select.value = defaultVal;
}

function fmtSize(bytes) {
  if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  return Math.max(1, Math.round(bytes / 1024)) + " KB";
}

async function loadOptions() {
  try {
    const res = await fetch("/api/options");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "加载选项失败");

    const firstAvailHand = (data.hands.find((h) => h.available) || {}).value || "";
    fillSelect(el("handSelect"), data.hands, { defaultVal: firstAvailHand });
    fillSelect(el("paperSelect"), data.papers, { defaultVal: "ruled_cream" });
    fillSelect(el("penSelect"), data.pens.map((p) => ({ value: p, label: PEN_LABELS[p] || p })), { defaultVal: "gel" });
    fillSelect(el("inkSelect"), data.inks, { allowEmpty: true, emptyLabel: "按纸张默认" });
    fillSelect(el("deskSelect"), data.desks, { allowEmpty: true, emptyLabel: "默认" });
    fillSelect(el("lightSelect"), data.lights, { allowEmpty: true, emptyLabel: "默认" });
    fillSelect(el("strikeStyleSelect"), data.strike_styles, { defaultVal: "auto" });
    fillSelect(el("figureStyleSelect"), data.figure_styles || ["freehand", "ruler"], { defaultVal: "freehand" });

    const looksBox = el("looksGroup");
    looksBox.innerHTML = "";
    for (const lk of data.looks) {
      const lbl = document.createElement("label");
      lbl.className = "check-item";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.value = lk;
      cb.checked = lk === "ipad" || lk === "pdf";
      lbl.appendChild(cb);
      lbl.appendChild(document.createTextNode(LOOK_LABELS[lk] || lk));
      looksBox.appendChild(lbl);
    }
    el("optStatus").textContent = `已就绪 · ${data.hands.filter((h) => h.available).length} 套可用字迹`;
  } catch (err) {
    el("optStatus").textContent = "选项加载失败：" + err.message;
  }
}

function bindSliders() {
  el("messyRange").addEventListener("input", () => {
    el("messyVal").textContent = Number(el("messyRange").value).toFixed(1);
  });
  el("strikeRange").addEventListener("input", () => {
    el("strikeVal").textContent = Number(el("strikeRange").value).toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
  });
  el("wobbleRange").addEventListener("input", () => {
    el("wobbleVal").textContent = Number(el("wobbleRange").value).toFixed(1);
  });
}

function loadFileObj(file) {
  if (!file) return;
  const name = file.name.toLowerCase();
  if (name.endsWith(".tex")) el("extSelect").value = ".tex";
  else el("extSelect").value = ".md";
  const reader = new FileReader();
  reader.onload = () => { el("editor").value = reader.result || ""; };
  reader.readAsText(file, "utf-8");
}

function setupEditorActions() {
  el("sampleBtn").addEventListener("click", () => {
    el("extSelect").value = ".md";
    el("editor").value = SAMPLE_MD;
  });
  el("fileInput").addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) loadFileObj(e.target.files[0]);
  });
  const dropWrap = el("dropWrap");
  dropWrap.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropWrap.classList.add("dragover");
  });
  dropWrap.addEventListener("dragleave", () => dropWrap.classList.remove("dragover"));
  dropWrap.addEventListener("drop", (e) => {
    e.preventDefault();
    dropWrap.classList.remove("dragover");
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      loadFileObj(e.dataTransfer.files[0]);
    }
  });
}

function showError(msg, hint) {
  const box = el("errorBox");
  el("errorMsg").textContent = msg;
  el("errorHint").textContent = hint ? "建议：" + hint : "";
  box.style.display = "block";
}

function clearError() {
  el("errorBox").style.display = "none";
}

async function doRender() {
  clearError();
  const text = el("editor").value;
  if (!text.trim()) {
    showError("请先输入作业内容或载入示例。");
    return;
  }
  const looks = Array.from(el("looksGroup").querySelectorAll("input:checked")).map((c) => c.value);
  if (!looks.length) {
    showError("请至少勾选一种输出样子（如 pdf 或 ipad）。");
    return;
  }

  const strikeStyle = el("strikeStyleSelect").value;
  const wobble = parseFloat(el("wobbleRange").value);
  const payload = {
    text,
    ext: el("extSelect").value,
    hand: el("handSelect").value,
    paper: el("paperSelect").value,
    pen: el("penSelect").value,
    ink: el("inkSelect").value || null,
    look: looks,
    desk: el("deskSelect").value || null,
    light: el("lightSelect").value || null,
    messy: parseFloat(el("messyRange").value),
    strikeouts: parseFloat(el("strikeRange").value),
    figure_style: el("figureStyleSelect").value,
    header: el("headerInput").value.trim() || null,
    page_numbers: el("pageNumbersChk").checked,
  };
  if (strikeStyle && strikeStyle !== "auto") payload.strike_style = strikeStyle;
  if (!Number.isNaN(wobble) && Math.abs(wobble - 1.0) > 1e-6) payload.figure_wobble = wobble;

  const btn = el("renderBtn");
  btn.disabled = true;
  el("renderStatus").textContent = "正在生成手写，请稍候…";
  try {
    const res = await fetch("/api/render", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error || "生成失败", data.hint);
      el("renderStatus").textContent = "生成失败";
      return;
    }

    el("renderStatus").textContent = `完成，用时 ${data.elapsed} 秒`;
    el("previewMeta").textContent = `共 ${data.files.length} 个文件 · 用时 ${data.elapsed}s`;

    const dl = el("downloads");
    dl.innerHTML = "";
    for (const f of data.files) {
      const a = document.createElement("a");
      a.className = "btn";
      a.href = f.url + "?download=1";
      a.download = f.name;
      a.textContent = `下载 ${f.name} (${fmtSize(f.size)})`;
      dl.appendChild(a);
    }

    const area = el("previewArea");
    area.innerHTML = "";
    const imgs = data.files.filter((f) => f.is_image);
    if (!imgs.length) {
      area.innerHTML = '<div class="empty">本次只生成了 PDF，请点击上方按钮下载查看（如需网页预览，请勾选 ipad 或 photo）。</div>';
    } else {
      for (const f of imgs) {
        const card = document.createElement("div");
        card.className = "preview-card";
        const cap = document.createElement("div");
        cap.className = "cap";
        const nameSpan = document.createElement("span");
        nameSpan.textContent = f.name;
        const sizeSpan = document.createElement("span");
        sizeSpan.textContent = fmtSize(f.size);
        cap.appendChild(nameSpan);
        cap.appendChild(sizeSpan);
        const link = document.createElement("a");
        link.href = f.url;
        link.target = "_blank";
        const img = document.createElement("img");
        img.src = f.url;
        img.alt = f.name;
        link.appendChild(img);
        card.appendChild(cap);
        card.appendChild(link);
        area.appendChild(card);
      }
    }
  } catch (err) {
    showError("请求失败：" + err.message);
    el("renderStatus").textContent = "请求异常";
  } finally {
    btn.disabled = false;
  }
}

bindSliders();
setupEditorActions();
el("renderBtn").addEventListener("click", doRender);
loadOptions();
</script>
</body>
</html>
"""
