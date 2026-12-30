"""Checks on the project page (site/build_site.py -> docs/index.html)."""
import importlib.util
import json
import re

import pandas as pd
import pytest

from src import config as C

ROOT = C.ROOT
PAGE = ROOT / "docs" / "index.html"
needs_results = pytest.mark.skipif(not (C.TAB / "model_comparison.csv").exists(), reason="run run_all.py first")


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "site" / "build_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _br(x, d):
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def _html():
    return PAGE.read_text(encoding="utf-8")


def _data(html):
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    return json.loads(m.group(1))


@needs_results
def test_build_runs_and_writes_page():
    out = _load_builder().build()
    assert out == PAGE and PAGE.exists() and PAGE.stat().st_size > 50_000
    assert (ROOT / "docs" / ".nojekyll").exists()


def test_page_is_self_contained_with_shared_css():
    html = _html()
    css = (ROOT / "site" / "style.css").read_text(encoding="utf-8")
    shared = (ROOT.parent / "_shared" / "site.css")
    if shared.exists():
        assert shared.read_text(encoding="utf-8") == css
    assert css.strip() in html
    assert "%%" not in html.split('<script type="application/json"')[0]


def test_embedded_json_parses():
    d = _data(_html())
    n = len(d["test"]["y"])
    assert all(len(d["test"][k]) == n for k in ["q", "n", "s", "persistence", "ols", "lasso", "hgb"])
    assert len(d["quarters"]) == 45 and d["quarters"][0] == "2015Q1" and d["quarters"][-1] == "2026Q1"
    assert all(len(v) == 45 for v in d["rates"].values())


@needs_results
def test_headline_numbers_equal_results():
    html = _html()
    mc = pd.read_csv(C.TAB / "model_comparison.csv")
    hp = json.loads((C.TAB / "hyperparameters.json").read_text())
    best = hp["1"]["best_model"]
    get = lambda m, col="rmse_pp": float(mc.query("horizon == 1 and model == @m")[col].iloc[0])  # noqa: E731
    kpi = dict(re.findall(r'data-kpi="(\w+)">([^<]*)<', html))
    assert len(kpi) <= 3
    assert kpi["rmse"] == f"{_br(get(best), 2)} vs {_br(get('persistence'), 2)} p.p."
    assert kpi["hgb"] == f"{_br(get('hgb'), 2)} p.p."
    r = pd.read_csv(C.TAB / "default_rate_by_segment_quarter.csv")
    last = r[(r["seg"] == 0) & (r["q"] == "2026Q1")]["dr_c"].iloc[0]
    assert kpi["dr"] == _br(100 * last, 1) + "%"
    d = _data(html)
    assert d["best"] == best
    for m in ["persistence", "ols", "lasso", "hgb"]:
        assert abs(d["metrics"][m]["rmse"] - get(m)) < 1e-12
    rank = pd.read_csv(C.TAB / "ranking_2026Q2.csv")
    assert [c["p"] for c in d["cells"]] == [round(v, 5) for v in rank["pred"]]
    # the boosting does not beat the linear model, and the page says so
    if get("hgb") >= get("ols"):
        assert "não supera" in html


def test_page_is_slim():
    html = _html()
    body = html.split("<body>")[1].split('<script type="application/json"')[0]
    assert body.count('class="kpi"') <= 3
    assert body.count('<div class="panel">') <= 3
    assert body.count("$$") // 2 <= 4
    assert 'id="replicar"' in body and body.index('id="replicar"') > body.index('id="metodologia"')
    steps = body.split('id="replicar"')[1].split("</ol>")[0]
    assert 5 <= steps.count("<li>") <= 7
    lim = body.split('id="limitacoes"')[1].split("<h2")[0]
    assert lim.count("<li>") <= 5 and "#limitations" in lim and "callout warn" in lim
    refs = body.split('id="referencias"')[1].split("</ul>")[0]
    assert 3 <= refs.count("<li>") <= 5
    assert "licença MIT" in body and "Construído com assistência de IA (Claude)" in body
    assert "não é opinião de crédito" in body
    assert ("liz" + "ard") not in html.lower()  # no former-employer names on the page
