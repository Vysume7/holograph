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


def test_homework_capsule_chain_centerline():
    from p3.homework import _capsule_chain_centerline

    # 5 overlapping small circular capsules along x = 1..5 mm
    theta = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rings = [np.stack([x + 0.35 * np.cos(theta), 10.0 + 0.35 * np.sin(theta)], 1) for x in [1.0, 2.0, 3.0, 4.0, 5.0]]
    # add more overlap by spacing 0.5mm apart
    rings = [np.stack([x + 0.35 * np.cos(theta), 10.0 + 0.35 * np.sin(theta)], 1) for x in [1.0, 1.5, 2.0, 2.5, 3.0]]
    cl = _capsule_chain_centerline(rings)
    assert cl is not None
    assert cl[0, 0] < cl[-1, 0]
    assert np.hypot(*(cl[-1] - cl[0])) >= 2.0
    # Disjoint rings (separate strokes far apart) must return None
    disjoint = [rings[0], rings[0] + np.array([5.0, 0.0])]
    assert _capsule_chain_centerline(disjoint) is None


def test_homework_dense_grid_uses_free_rows_and_cpu_row_path():
    import pytest

    torch = pytest.importorskip("torch")
    from p3.homework import row_path, rows_of

    # Synthetic page with 5.6 mm dense grid lines and 2 strokes forming 1 row (spanning grid line at 11.2 mm)
    s1 = np.array([[10.0, 9.0], [10.0, 13.0], [13.0, 13.0]])
    s2 = np.array([[15.0, 9.2], [15.0, 12.8]])
    page = {"rules": [5.6 * i for i in range(1, 15)], "strokes": [s1, s2]}
    rows = rows_of(page)
    # Without dense-grid guard, s1 (cy=11.0) and s2 (cy=11.0) or tall strokes could split across 11.2mm
    s3 = np.array([[18.0, 9.5], [18.0, 13.5]])  # cy=11.5 > 11.2!
    page["strokes"] = [s1, s2, s3]
    rows = rows_of(page)
    assert any(len(v) == 3 for v in rows.values())

    class DummyRecog(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(64 * 64, 4)

        def forward(self, x):
            assert x.device.type == "cpu"
            out = torch.zeros((x.shape[0], 4), device=x.device)
            out[:, 1] = 5.0
            return out

    from types import SimpleNamespace
    cls_kind = np.array([0, 0, 1, 2])
    kinds = ("cjk", "digit", "latin", "punct")
    rp = row_path([s1, s2, s3], DummyRecog().eval(), cls_kind, kinds, SimpleNamespace(max_merge=4, w_geo=0.3, char_cost=1.0))
    assert rp is not None


def test_train_script_strict_neat_and_sheet_ratio():
    from scripts.train_and_eval_my_hand import _is_strict_neat, _sample_training_batch

    assert _is_strict_neat({"slant": -5.0, "stroke_ratio": 0.85, "score": 0.95})
    assert not _is_strict_neat({"slant": 12.0, "stroke_ratio": 0.90, "score": 0.95})
    assert not _is_strict_neat({"slant": 3.0, "stroke_ratio": 0.60, "score": 0.95})
    assert not _is_strict_neat({"slant": 3.0, "stroke_ratio": 0.90, "score": 0.85})

    rng = np.random.default_rng(42)
    sheet = [(f"s{i}", [np.zeros((2, 2))]) for i in range(10)]
    extra = [(f"e{i}", [np.zeros((2, 2))]) for i in range(20)]
    batch = _sample_training_batch(rng, sheet, extra, batch=20, sheet_ratio=0.65)
    assert len(batch) == 20
    assert sum(1 for ch, _ in batch if ch.startswith("s")) == 13
    assert sum(1 for ch, _ in batch if ch.startswith("e")) == 7
