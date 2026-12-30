"""Data integrity: row counts, no duplicates, quota identities, quarter aggregation."""
import pandas as pd
import pytest

from src import config as C

MONTHLY = C.PROCESSED / "monthly.parquet"
QUARTERLY = C.PROCESSED / "quarterly.parquet"
pytestmark = pytest.mark.skipif(not MONTHLY.exists(), reason="run run_all.py first")


@pytest.fixture(scope="module")
def m():
    return pd.read_parquet(MONTHLY)


@pytest.fixture(scope="module")
def q():
    return pd.read_parquet(QUARTERLY)


def test_all_months_present(m):
    assert len(C.months()) == 137
    got = sorted(m["date"].dt.strftime("%Y%m").unique())
    assert got == C.months()
    audit = pd.read_csv(C.TAB / "data_audit_months.csv", dtype={"month": str})
    assert audit["rows"].sum() == len(m)


def test_row_count_pinned(m):
    # pinned on the access date (2026-12-30); BCB may republish files, which would move this number
    assert len(m) == 120_508
    assert m["cnpj"].nunique() == 194


def test_no_duplicates_and_keys(m):
    assert not m.duplicated(["cnpj", "seg", "date"]).any()
    assert set(m["seg"].unique()) == set(C.SEGMENTS)
    assert m["cnpj"].str.fullmatch(r"\d{8}").all()


def test_counts_non_negative(m):
    assert (m[C.COUNT_COLS] >= 0).all().all()


def test_quota_identity_on_consistent_rows(m):
    ok = m[~m["inconsistent"]]
    assert (ok["active"] == ok["contemp"] + ok["noncontemp"]).all()
    gap = (ok["active"] - ok["current"] - ok["contemp_def"] - ok["noncontemp_def"]).abs()
    assert (gap <= (0.01 * ok["active"]).clip(lower=1)).all()
    assert (ok["contemp_def"] <= ok["contemp"]).all() and (ok["noncontemp_def"] <= ok["noncontemp"]).all()
    # the rule flags few rows
    assert m["inconsistent"].sum() == 222
    assert m["inconsistent"].mean() < 0.002


def test_quarterly_stocks_and_flows(m, q):
    qe = m[m["date"].dt.month.isin([3, 6, 9, 12])]
    assert len(q) == len(qe)
    assert q["q"].min() == "2015Q1" and q["q"].max() == "2026Q1"
    # flows: sum over the quarter's three months, checked for one quarter
    mm = m[m["date"].between("2024-04-01", "2024-06-01")].groupby(["cnpj", "seg"])["sold"].sum()
    qq = q[q["q"] == "2024Q2"].set_index(["cnpj", "seg"])["sold_q"]
    assert (mm.reindex(qq.index) == qq).all()
    # stocks equal the quarter-end month
    s = m[m["date"] == "2024-06-01"].set_index(["cnpj", "seg"])["contemp_def"]
    assert (s.reindex(qq.index) == q[q["q"] == "2024Q2"].set_index(["cnpj", "seg"])["contemp_def"]).all()
