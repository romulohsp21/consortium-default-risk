"""Lagged features and targets on the quarterly administrator x segment panel (docs/design.md 3-4)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _rate(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def add_contemporaneous(q: pd.DataFrame) -> pd.DataFrame:
    """Everything measured at quarter t from quarter-t data only."""
    q = q.copy()
    q["dr_c"] = _rate(q["contemp_def"], q["contemp"])
    q["dr_nc"] = _rate(q["noncontemp_def"], q["noncontemp"])
    q["excl_rate"] = _rate(q["excluded"], q["active"] + q["excluded"])
    q["log_active"] = np.log(q["active"].where(q["active"] > 0))
    q["sales_rate"] = _rate(q["sold_q"], q["active"])
    q["contemp_rate_q"] = _rate(q["contemp_q"], q["active"])
    q["contemp_share"] = _rate(q["contemp"], q["active"])
    q["paid_share"] = _rate(q["paid"], q["active"])
    q["pending_share"] = _rate(q["credit_pending"], q["contemp"])
    q["log_quotas_per_group"] = np.log(pd.Series(_rate(q["active"], q["groups"]), index=q.index).where(lambda s: s > 0))
    # administrator concentration across segments and market share within the segment (same quarter)
    tot_adm = q.groupby(["cnpj", "q"])["active"].transform("sum")
    sh = _rate(q["active"], tot_adm)
    q["_sh2"] = sh ** 2
    q["adm_hhi"] = q.groupby(["cnpj", "q"])["_sh2"].transform("sum").where(tot_adm > 0)
    tot_seg = q.groupby(["seg", "q"])["active"].transform("sum")
    q["mkt_share"] = _rate(q["active"], tot_seg)
    seg = q.groupby(["seg", "q"])[["contemp_def", "contemp"]].transform("sum")
    q["seg_dr_c"] = _rate(seg["contemp_def"], seg["contemp"])
    q["eligible_t"] = (q["contemp"] >= C.MIN_CONTEMP) & ~q["inconsistent"]
    return q.drop(columns="_sh2")


def _shift(q: pd.DataFrame, cols: list[str], k: int) -> pd.DataFrame:
    """Values of `cols` at quarter q-k (k>0) or q+|k| (k<0), aligned on (cnpj, seg, q). Exact calendar
    alignment: a missing quarter gives NaN, never the nearest available one."""
    s = q[["cnpj", "seg", "q"] + cols].copy()
    s["q"] = s["q"] + k
    return q[["cnpj", "seg", "q"]].merge(s, on=["cnpj", "seg", "q"], how="left")[cols]


def build(q: pd.DataFrame) -> pd.DataFrame:
    q = add_contemporaneous(q).sort_values(["cnpj", "seg", "q"]).reset_index(drop=True)
    for k in (1, 4):
        lag = _shift(q, ["dr_c", "eligible_t", "inconsistent"], k)
        q[f"dr_c_l{k}"] = lag["dr_c"].where(lag["eligible_t"].eq(True))  # design 4: NaN if not eligible then
    l4 = _shift(q, ["active", "inconsistent"], 4)
    ok = l4["inconsistent"].eq(False) & (l4["active"] > 0) & (q["active"] > 0)
    q["growth_yoy"] = np.where(ok, np.log(q["active"].where(q["active"] > 0) / l4["active"].where(l4["active"] > 0)), np.nan)
    for h in C.HORIZONS:
        lead = _shift(q, ["dr_c", "eligible_t"], -h)
        q[f"y_h{h}"] = lead["dr_c"].where(lead["eligible_t"].eq(True))
        q[f"target_q_h{h}"] = (q["q"] + h).astype(str)
    q["seg"] = q["seg"].astype(int)
    return q


def model_sample(f: pd.DataFrame, h: int, with_target: bool = True) -> pd.DataFrame:
    """Eligible rows with complete features (and, by default, an observed target)."""
    m = f["eligible_t"] & f[C.FEATURES].notna().all(axis=1)
    if with_target:
        m &= f[f"y_h{h}"].notna()
    return f[m].copy()


def sample_flow(f: pd.DataFrame) -> pd.DataFrame:
    rows = [("cell-quarters, 2015Q1-2026Q1", len(f)),
            ("  with active quotas > 0", int((f["active"] > 0).sum())),
            ("  contemplated quotas >= 100", int((f["contemp"] >= C.MIN_CONTEMP).sum())),
            ("  ... and consistent (design 10)", int(f["eligible_t"].sum())),
            ("  ... and all features available", int((f["eligible_t"] & f[C.FEATURES].notna().all(axis=1)).sum()))]
    for h in C.HORIZONS:
        s = model_sample(f, h)
        test = s[f"target_q_h{h}"].between(C.TEST_FIRST, C.TEST_LAST)
        train = s[f"target_q_h{h}"] < C.TEST_FIRST
        rows += [(f"h={h}: with observed eligible target", len(s)),
                 (f"h={h}: train (target <= 2025Q1)", int(train.sum())),
                 (f"h={h}: test (target 2025Q2-2026Q1)", int(test.sum()))]
    rows.append(("forecast rows (features at 2026Q1)", int(len(model_sample(f, 1, False).query("q == @pd.Period('2026Q1')")))))
    return pd.DataFrame(rows, columns=["step", "n"])
