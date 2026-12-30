"""Read the segment files into a monthly panel, check identities, build the quarterly panel."""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

from . import config as C


def read_month(ym: str) -> pd.DataFrame:
    with zipfile.ZipFile(C.RAW / f"{ym}Consorcios.zip") as z:
        name = [n for n in z.namelist() if n.endswith("Segmentos_Consolidados.csv")]
        assert len(name) == 1, (ym, z.namelist())
        raw = z.read(name[0])
    df = pd.read_csv(io.BytesIO(raw), sep=";", encoding="latin1", decimal=",",
                     dtype={"CNPJ_da_Administradora": str})
    assert list(df.columns) == list(C.FIELDS), (ym, list(df.columns))
    df = df.rename(columns=C.FIELDS)
    df["cnpj"] = df["cnpj"].str.strip().str.zfill(8)
    df["name"] = df["name"].str.strip()
    assert (df["date"].astype(str) == ym).all(), ym
    return df


def build_monthly() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, audit = [], []
    for ym in C.months():
        d = read_month(ym)
        audit.append({"month": ym, "rows": len(d), "administrators": d["cnpj"].nunique()})
        frames.append(d)
    m = pd.concat(frames, ignore_index=True)
    m["date"] = pd.to_datetime(m["date"].astype(str), format="%Y%m")
    for c in C.COUNT_COLS:
        m[c] = m[c].astype("int64")
    m["active"] = m["contemp"] + m["noncontemp"]
    m["inconsistent"] = inconsistent(m)
    return m, pd.DataFrame(audit)


def inconsistent(m: pd.DataFrame) -> pd.Series:
    """docs/design.md section 10: identity gap above max(1, 1% of active) or defaults above their stock."""
    gap = (m["active"] - (m["current"] + m["contemp_def"] + m["noncontemp_def"])).abs()
    return ((gap > np.maximum(1, 0.01 * m["active"])) | (m["contemp_def"] > m["contemp"])
            | (m["noncontemp_def"] > m["noncontemp"]))


def check_monthly(m: pd.DataFrame) -> dict:
    """Integrity checks of docs/design.md 2.3; returns counts (also asserted in tests)."""
    dup = int(m.duplicated(["cnpj", "seg", "date"]).sum())
    gap = (m["active"] - (m["current"] + m["contemp_def"] + m["noncontemp_def"])).abs()
    out = {
        "rows": len(m), "months": m["date"].nunique(), "administrators": m["cnpj"].nunique(),
        "duplicates": dup,
        "identity_max_gap": int(gap.max()),
        "identity_rows_gap_gt1": int((gap > 1).sum()),
        "negative_counts": int((m[C.COUNT_COLS] < 0).sum().sum()),
        "contemp_def_gt_contemp": int((m["contemp_def"] > m["contemp"]).sum()),
        "noncontemp_def_gt_noncontemp": int((m["noncontemp_def"] > m["noncontemp"]).sum()),
        "inconsistent_rows": int(m["inconsistent"].sum()),
        "segments": sorted(int(s) for s in m["seg"].unique()),
    }
    return out


def build_quarterly(m: pd.DataFrame) -> pd.DataFrame:
    """Quarter-end stocks + flows summed over the quarter's three months."""
    m = m.copy()
    m["q"] = m["date"].dt.to_period("Q")
    flows = m.groupby(["cnpj", "seg", "q"])[["sold", "contemp_m"]].sum().rename(
        columns={"sold": "sold_q", "contemp_m": "contemp_q"})
    nmon = m.groupby(["cnpj", "seg", "q"]).size().rename("n_months")
    qe = m[m["date"].dt.month.isin([3, 6, 9, 12])].set_index(["cnpj", "seg", "q"])
    q = qe.join(flows).join(nmon).reset_index()
    q = q.drop(columns=["sold", "contemp_m"])
    # latest name per administrator (labels only)
    last = m.sort_values("date").groupby("cnpj")["name"].last()
    q["name_latest"] = q["cnpj"].map(last)
    return q.sort_values(["cnpj", "seg", "q"]).reset_index(drop=True)


def run() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    m, audit = build_monthly()
    chk = check_monthly(m)
    assert chk["duplicates"] == 0 and chk["negative_counts"] == 0, chk
    q = build_quarterly(m)
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    m.to_parquet(C.PROCESSED / "monthly.parquet", index=False)
    qq = q.copy()
    qq["q"] = qq["q"].astype(str)
    qq.to_parquet(C.PROCESSED / "quarterly.parquet", index=False)
    audit.to_csv(C.TAB / "data_audit_months.csv", index=False)
    pd.Series(chk, dtype=object).to_csv(C.TAB / "data_checks.csv", header=["value"])
    return m, q, chk
