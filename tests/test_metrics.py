"""Metrics recompute from the saved predictions; ranking table is consistent."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src import config as C

pytestmark = pytest.mark.skipif(not (C.TAB / "model_comparison.csv").exists(), reason="run run_all.py first")
MODELS = ["persistence", "ols", "lasso", "hgb", "hgb_cat"]


@pytest.mark.parametrize("h", C.HORIZONS)
def test_metrics_recompute(h):
    p = pd.read_csv(C.TAB / f"test_predictions_h{h}.csv")
    mc = pd.read_csv(C.TAB / "model_comparison.csv").query("horizon == @h").set_index("model")
    for m in MODELS:
        e = p["actual"] - p[f"pred_{m}"]
        assert np.isclose(100 * np.sqrt((e ** 2).mean()), mc.loc[m, "rmse_pp"])
        assert np.isclose(100 * e.abs().mean(), mc.loc[m, "mae_pp"])
        rho, cap = [], []
        for _, g in p.groupby("target_q"):
            rho.append(spearmanr(g["actual"], g[f"pred_{m}"]).statistic)
            k = int(np.ceil(0.1 * len(g)))
            cap.append(len(set(g.nlargest(k, "actual").index) & set(g.nlargest(k, f"pred_{m}").index)) / k)
        assert np.isclose(np.mean(rho), mc.loc[m, "spearman"])
        assert abs(np.mean(cap) - mc.loc[m, "top_decile_capture"]) < 0.02  # ties may order differently
    assert (p["target_q"].between(C.TEST_FIRST, C.TEST_LAST)).all()
    # persistence = current rate
    assert mc.loc["persistence", "n_test"] == len(p)


def test_predictions_in_unit_interval():
    for h in C.HORIZONS:
        p = pd.read_csv(C.TAB / f"test_predictions_h{h}.csv")
        v = p[[f"pred_{m}" for m in MODELS]]
        assert ((v >= 0) & (v <= 1)).all().all()


def test_ranking_table():
    r = pd.read_csv(C.TAB / "ranking_2026Q2.csv", dtype={"cnpj": str})
    hp = json.loads((C.TAB / "hyperparameters.json").read_text())
    assert (r["model_used"] == hp["1"]["best_model"]).all()
    assert r["pred"].is_monotonic_decreasing and list(r["rank"]) == list(range(1, len(r) + 1))
    assert not r.duplicated(["cnpj", "seg"]).any()
    assert (r["contemp"] >= C.MIN_CONTEMP).all()
    # drivers are additive: base + sum(contributions) = prediction (before clipping to [0, 1])
    c = pd.read_csv(C.TAB / "ranking_2026Q2_contributions.csv", dtype={"cnpj": str})
    c = c.rename(columns={"seg": "seg_contrib"}).rename(columns={"seg_code": "seg"})
    m = r[["cnpj", "seg", "pred", "base_value"]].merge(c, on=["cnpj", "seg"], validate="1:1")
    assert len(m) == len(r)
    tot = m["base_value"] + m[C.FEATURES + ["seg_contrib"]].sum(axis=1)
    inside = (tot > 0) & (tot < 1)
    assert np.allclose(tot[inside], m.loc[inside, "pred"], atol=1e-9)
    txt = (C.TAB / "ranking_2026Q2_top20.md").read_text(encoding="utf-8")
    assert "not a credit opinion" in txt


def test_shap_additivity_saved():
    d = pd.read_csv(C.TAB / "shap_test_h1.csv")
    imp = pd.read_csv(C.TAB / "feature_importance_h1.csv").set_index("feature")
    for f in imp.index:
        assert np.isclose(100 * d[f"shap_{f}"].abs().mean(), imp.loc[f, "mean_abs_shap_pp"])
