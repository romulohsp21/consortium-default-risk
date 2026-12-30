"""No look-ahead in features, exact lag/lead alignment, and a correct out-of-time split."""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import features, models

QUARTERLY = C.PROCESSED / "quarterly.parquet"
pytestmark = pytest.mark.skipif(not QUARTERLY.exists(), reason="run run_all.py first")


@pytest.fixture(scope="module")
def q():
    d = pd.read_parquet(QUARTERLY)
    d["q"] = pd.PeriodIndex(d["q"], freq="Q")
    return d


@pytest.fixture(scope="module")
def f(q):
    return features.build(q)


def test_features_do_not_use_the_future(q, f):
    """Scramble every quarter after T: no feature at or before T may change."""
    T = pd.Period("2022Q2")
    q2 = q.copy()
    fut = q2["q"] > T
    rng = np.random.default_rng(1)
    for c in ["contemp", "contemp_def", "noncontemp", "noncontemp_def", "excluded", "sold_q", "contemp_q", "paid",
              "credit_pending", "groups"]:
        q2.loc[fut, c] = rng.integers(0, 10_000, fut.sum())
    q2["active"] = q2["contemp"] + q2["noncontemp"]
    f2 = features.build(q2)
    a = f[f["q"] <= T].set_index(["cnpj", "seg", "q"])[C.FEATURES].sort_index()
    b = f2[f2["q"] <= T].set_index(["cnpj", "seg", "q"])[C.FEATURES].sort_index()
    pd.testing.assert_frame_equal(a, b)


def test_lags_and_leads_are_exact_calendar_quarters(f):
    g = f.set_index(["cnpj", "seg", "q"])
    s = f[f["dr_c_l4"].notna() & f["y_h1"].notna()].sample(200, random_state=0)
    for r in s.itertuples():
        assert np.isclose(r.dr_c_l4, g.loc[(r.cnpj, r.seg, r.q - 4), "dr_c"])
        assert np.isclose(r.y_h1, g.loc[(r.cnpj, r.seg, r.q + 1), "dr_c"])
    # a gap in the panel gives NaN, not the nearest quarter
    assert f["dr_c_l1"].isna().sum() > 0


def test_target_definition(f):
    r = f[f["y_h4"].notna()].iloc[100]
    nxt = f[(f["cnpj"] == r["cnpj"]) & (f["seg"] == r["seg"]) & (f["q"] == r["q"] + 4)].iloc[0]
    assert np.isclose(r["y_h4"], nxt["contemp_def"] / nxt["contemp"])
    assert nxt["contemp"] >= C.MIN_CONTEMP


@pytest.mark.parametrize("h", C.HORIZONS)
def test_out_of_time_split(f, h):
    s = features.model_sample(f, h)
    train, test = models.split(s, h)
    assert train[f"target_q_h{h}"].max() == "2025Q1"
    assert test[f"target_q_h{h}"].min() == C.TEST_FIRST and test[f"target_q_h{h}"].max() == C.TEST_LAST
    assert set(train.index).isdisjoint(test.index)
    # the last training feature quarter is h quarters before the first test target
    assert (train["q"] + h).max() <= pd.Period("2025Q1")
    # CV folds never validate on a target quarter earlier than a training target
    for tr, va in models.cv_folds(train, h):
        assert train.loc[tr, f"target_q_h{h}"].max() < train.loc[va, f"target_q_h{h}"].min()


def test_linear_prep_uses_train_only(f):
    s = features.model_sample(f, 1)
    train, test = models.split(s, 1)
    p = models.LinearPrep().fit(train)
    z = p.transform(train)
    assert np.allclose(z[C.FEATURES].mean(), 0, atol=1e-9)
    p2 = models.LinearPrep().fit(pd.concat([train, test]))
    assert not np.allclose(p.mu, p2.mu)
