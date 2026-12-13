import json
import subprocess
import sys
import threading
import urllib.request

import numpy as np


def test_new_papers_and_aliases():
    from holograph import env

    env.setup()
    names = {p for p, _, _ in env.papers()}
    for p in ("university_hw", "uni_lab_grid", "exam_paper", "looseleaf_b5"):
        assert p in names
        assert env.resolve_paper(p) == p

    assert env.resolve_paper("hw") == "university_hw"
    assert env.resolve_paper("exam") == "exam_paper"
    assert env.resolve_paper("looseleaf") == "looseleaf_b5"
    assert env.resolve_paper("lab_grid") == "uni_lab_grid"


def test_new_photo_lighting_presets():
    from p9.photo import lighting

    rng = np.random.default_rng(42)
    for kind in ("classroom", "warm_desk"):
        out = lighting(kind, 240, 180, rng)
        assert out.shape == (240, 180, 3)
        assert np.isfinite(out).all()
        assert out.min() > 0.0


def test_doc_preprocess_markdown_and_merged_table():
    from p6 import doc

    wrapped = (
        "```markdown\n"
        "# 题目 1\n\n"
        "设 α ≤ β，γ ≥ 0 且 x ≠ 0。\n\n"
        "  \\[\n"
        "  x^2 + 1 = 2\n"
        "  \\]\n"
        "```"
    )
    cleaned = doc.preprocess_markdown(wrapped)
    assert not cleaned.lstrip().startswith("```")
    assert "$\\alpha$" in cleaned
    assert "$\\le$" in cleaned
    assert "$\\ge$" in cleaned
    assert "$\\ne$" in cleaned

    blocks, _, _ = doc.parse(wrapped, "markdown")
    assert any(b[0] == "math" and "x^2 + 1 = 2" in b[1] for b in blocks)

    # HTML table with colspan and rowspan -> parsed by pandoc into rectangular rows
    html_tbl = (
        "<table>"
        "<tr><th colspan='2'>Header</th><th>C</th></tr>"
        "<tr><td rowspan='2'>A</td><td>B1</td><td>C1</td></tr>"
        "<tr><td>B2</td><td>C2</td></tr>"
        "</table>"
    )
    ast = doc.to_ast(html_tbl, "html")
    tbl_node = next(b for b in ast["blocks"] if b["t"] == "Table")
    rows = doc._table(tbl_node["c"])
    assert len(rows) == 3
    assert all(len(r) == 3 for r in rows)
    assert rows[0] == ["Header", "", "C"]
    assert rows[1] == ["A", "B1", "C1"]
    assert rows[2] == ["", "B2", "C2"]


def test_texmath_cancel_bm_and_zero_syntax_warning():
    r = subprocess.run(
        [sys.executable, "-W", "error::SyntaxWarning", "-c", "import p6.texmath"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr

    from p6 import texmath

    glyphs, rules = texmath.layout(r"\cancel{x} + \bm{v}")
    assert len(glyphs) >= 4
    assert isinstance(rules, list)


def test_figure_wobble():
    from p8 import figure

    fig = figure.compile_fig(r"\begin{tikzpicture}\draw (0,0) -- (3,0);\end{tikzpicture}")
    assert "error" not in fig
    p_lo = figure.hand_paths(fig, 2.0, 20.0, np.random.default_rng(7), wobble=0.5)
    p_hi = figure.hand_paths(fig, 2.0, 20.0, np.random.default_rng(7), wobble=1.5)
    assert p_lo and p_hi
    dev_lo = float(np.max(np.abs(p_lo[0][:, 1] - p_lo[0][0, 1])))
    dev_hi = float(np.max(np.abs(p_hi[0][:, 1] - p_hi[0][0, 1])))
    assert dev_hi > dev_lo


def test_messy_presets_and_strikeout_styles():
    from p2.page import StylePage
    from p3.messy import MESSY_PRESETS, resolve_messy

    assert set(MESSY_PRESETS) >= {"exam", "normal", "rushed", "deadline"}
    assert resolve_messy("exam") == MESSY_PRESETS["exam"]
    assert resolve_messy("1.25") == (1.25, 1.25)

    expected_added = {"single": 1, "double": 2, "scribble": 1}
    for style in ("single", "double", "scribble", "auto"):
        sp = StylePage.__new__(StylePage)
        sp.rng = np.random.RandomState(1)
        sp.strike_style = style
        sp.glyphs = []
        drawn = []
        sp.src = type(
            "S",
            (),
            {
                "g": {
                    "cjk": {
                        "永": [[np.array([[0.1, 0.1], [0.8, 0.8]])]],
                        "和": [[np.array([[0.1, 0.1], [0.8, 0.8]])]],
                    },
                    "en": {},
                    "own_cjk": {},
                    "own_warp": {},
                }
            },
        )()

        def _place(ch, x, baseline, em, ink_w=None):
            sp.glyphs.append({"ch": ch, "kind": "cjk", "strokes": [np.array([[10.0, 20.0], [40.0, 60.0]])]})
            return em * 0.8

        sp.place = _place
        sp.pen = type("P", (), {"stroke": lambda self, pts, dark=1.0: drawn.append(pts)})()
        sp.crossed_out("永", 100.0, 200.0, 50.0)
        assert sp.glyphs[-1]["kind"] == "crossed"
        if style in expected_added:
            assert len(drawn) == expected_added[style]
        else:
            assert len(drawn) >= 1


def test_web_server_smoke():
    from holograph.web import make_server

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    srv = make_server("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with opener.open(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "holograph" in html.lower()

        with opener.open(f"http://127.0.0.1:{port}/api/options", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert len(data["hands"]) >= 15
            assert len(data["papers"]) >= 30
    finally:
        srv.shutdown()
        srv.server_close()


def test_merge_through_junctions_fast_and_accurate():
    import time
    from p3.paper import merge_through_junctions

    s1 = np.column_stack([np.linspace(0.0, 10.0, 6), np.zeros(6)])
    s2 = np.column_stack([np.linspace(11.5, 21.5, 6), np.zeros(6)])
    s_perp = np.column_stack([np.full(6, 10.8), np.linspace(1.0, 11.0, 6)])
    merged = merge_through_junctions([s1, s2, s_perp], tol=2.5)
    assert len(merged) == 2
    lengths = sorted(len(s) for s in merged)
    assert lengths == [6, 11]

    many = [
        np.column_stack([np.linspace(0.0, 10.0, 6) + (i % 50) * 30.0, np.full(6, (i // 50) * 30.0)])
        for i in range(2000)
    ]
    t0 = time.monotonic()
    out = merge_through_junctions(many, tol=2.5)
    dt = time.monotonic() - t0
    assert len(out) == 2000
    assert dt < 1.0, f"merge_through_junctions took {dt:.2f}s for 2000 strokes"


def test_sdt_sample_gmm_temperature():
    import pytest

    torch = pytest.importorskip("torch")
    from p2.generate import _sample_gmm

    torch.manual_seed(0)
    logits = torch.randn(4, 123)
    det_a = _sample_gmm(logits, temp=0.0)
    det_b = _sample_gmm(logits, temp=0.0)
    assert det_a.shape == (4, 5)
    assert torch.allclose(det_a, det_b)
    assert torch.allclose(det_a[:, 2:].sum(dim=-1), torch.ones(4))

    torch.manual_seed(0)
    samp_a = _sample_gmm(logits, temp=0.45)
    torch.manual_seed(1)
    samp_b = _sample_gmm(logits, temp=0.45)
    assert samp_a.shape == (4, 5)
    assert torch.isfinite(samp_a).all()
    assert torch.allclose(samp_a[:, 2:].sum(dim=-1), torch.ones(4))
    assert not torch.allclose(samp_a[:, :2], samp_b[:, :2])


def test_p11_read_filters_outlined_printed_text():
    from p11.read import _printed

    # Printed template rectangle + user stroke + outlined template glyph + unprinted user fill
    rect_path = ("f", [np.array([[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]])], 0.0, (0.5, 0.5, 0.5), None, None)
    outlined_text = ("f", [np.array([[30.2, 12.1], [32.0, 12.1], [32.0, 14.5], [30.2, 14.5]])], 0.0, (0.2, 0.2, 0.2), None, None)
    stroked_ink_in_box = ("s", [np.array([[30.3, 12.2], [31.9, 14.2]])], 0.3, None, (0.1, 0.1, 0.1), None)
    filled_user_ink = ("f", [np.array([[55.0, 55.0], [58.0, 55.0], [58.0, 58.0], [55.0, 58.0]])], 0.0, (0.1, 0.1, 0.1), None, None)

    blank = [rect_path]
    blank_text = [(30.0, 12.0, 32.5, 14.8)]
    flags = _printed([rect_path, outlined_text, stroked_ink_in_box, filled_user_ink], blank, blank_text=blank_text)
    assert flags == [True, True, False, False]


def test_guarded_pool_respects_model_device():
    import pytest

    torch = pytest.importorskip("torch")
    from p3.generate import guarded_pool

    class DummyRecog(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(64 * 64, 3)

        def forward(self, x):
            assert x.device == self.proj.weight.device
            out = torch.full((x.shape[0], 3), -10.0, device=x.device)
            out[:, 1] = 10.0
            return out

    rec = DummyRecog().eval()
    cls = {"A": 1}
    rng = np.random.default_rng(0)
    glyphs = [("A", [np.array([[0.2, 0.8], [0.5, 0.2], [0.8, 0.8]]), np.array([[0.3, 0.6], [0.7, 0.6]])])]
    pool = guarded_pool(glyphs, rec, cls, rng, n=4, tries=3)
    assert "A" in pool
    assert len(pool["A"]) == 4


def test_env_gpu_ok_supports_mps_and_cuda(monkeypatch):
    import pytest

    torch = pytest.importorskip("torch")
    from holograph import env

    old_cached = env._gpu
    try:
        env._gpu = None
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        mps = getattr(torch.backends, "mps", None)
        if mps is not None:
            monkeypatch.setattr(mps, "is_available", lambda: True)
            assert env.gpu_ok() is True
            env._gpu = None
            monkeypatch.setattr(mps, "is_available", lambda: False)
            assert env.gpu_ok() is False
        else:
            assert env.gpu_ok() is False
    finally:
        env._gpu = old_cached


def test_neatest_choose_respects_model_device():
    import pytest

    torch = pytest.importorskip("torch")
    from p10.neatest import choose

    class DummyRecog(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(64 * 64, 3)

        def forward(self, x):
            assert x.device == self.proj.weight.device
            out = torch.full((x.shape[0], 3), -10.0, device=x.device)
            out[:, 1] = 10.0
            return out

    rec = DummyRecog().eval()
    cls = {"永": 1}
    glyph = [np.array([[0.2, 0.2], [0.8, 0.2]]), np.array([[0.5, 0.2], [0.5, 0.8]])]
    chosen = choose({"永": [glyph, glyph]}, rec, cls, keep_p=0.9, square=0.0)
    assert "永" in chosen
    assert len(chosen["永"]) == 2


def test_finetune_get_mixture_coef_device_agnostic():
    import pytest

    torch = pytest.importorskip("torch")
    from p3.finetune import _get_mixture_coef

    preds = torch.randn(4, 123)
    out = _get_mixture_coef(preds)
    assert len(out) == 7
    assert all(t.device.type == "cpu" and torch.isfinite(t).all() for t in out)
    assert float(out[3].max()) <= 500.0 and float(out[4].max()) <= 500.0
