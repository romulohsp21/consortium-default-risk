"""Build the GitHub Pages project page (docs/index.html) from this repo's own results/.

Reads results/tables (produced by `python run_all.py`), embeds the numbers as JSON, inlines site/style.css
and writes one self-contained docs/index.html. No network calls at build time. Standard library + pandas only.

Usage:  python site/build_site.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

AUTHOR = "Rômulo Henrique Sabino Pereira"
REPO = "consortium-default-risk"
GITHUB = f"https://github.com/romulohsp21/{REPO}"
PAGE_URL = f"https://romulohsp21.github.io/{REPO}/"

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
TAB = ROOT / "results" / "tables"
OUT = ROOT / "docs" / "index.html"

SEG_PT = {0: "Todos os segmentos", 1: "Imóveis", 2: "Veículos pesados e máquinas", 3: "Automóveis",
          4: "Motocicletas", 5: "Outros bens duráveis", 6: "Serviços turísticos"}
MODEL_PT = {"persistence": "Persistência", "ols": "MQO (linear)", "lasso": "Lasso", "hgb": "Gradient boosting"}
FEATURE_PT = {
    "dr_c": "Inadimplência dos contemplados (t)",
    "dr_c_l1": "Inadimplência dos contemplados (t−1)",
    "dr_c_l4": "Inadimplência dos contemplados (t−4)",
    "dr_nc": "Inadimplência dos não contemplados",
    "excl_rate": "Taxa de exclusão",
    "log_active": "Tamanho (log das cotas ativas)",
    "growth_yoy": "Crescimento anual das cotas",
    "sales_rate": "Vendas no trimestre / cotas ativas",
    "contemp_rate_q": "Contemplações no trimestre / ativas",
    "contemp_share": "Parcela já contemplada",
    "paid_share": "Parcela quitada",
    "pending_share": "Crédito pendente / contempladas",
    "fee": "Taxa de administração",
    "log_quotas_per_group": "Cotas por grupo (log)",
    "adm_hhi": "Concentração da administradora (HHI)",
    "mkt_share": "Participação no segmento",
    "seg_dr_c": "Inadimplência do segmento",
    "seg": "Segmento",
}


# ----------------------------------------------------------------------------- formatting (pt-BR)
def br(x: float, d: int = 2) -> str:
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x: float, d: int = 1) -> str:
    """share (0.123) -> '12,3%'."""
    return br(100 * x, d) + "%"


def qlabel(q: str) -> str:
    """'2026Q1' -> '1º tri/2026'."""
    return f"{q[-1]}º tri/{q[:4]}"


# ----------------------------------------------------------------------------- results
def read_results() -> dict:
    return {
        "mc": pd.read_csv(TAB / "model_comparison.csv"),
        "boot": pd.read_csv(TAB / "bootstrap_rmse_differences.csv"),
        "hp": json.loads((TAB / "hyperparameters.json").read_text()),
        "rates": pd.read_csv(TAB / "default_rate_by_segment_quarter.csv"),
        "imp": pd.read_csv(TAB / "feature_importance_h1.csv"),
        "rank": pd.read_csv(TAB / "ranking_2026Q2.csv", dtype={"cnpj": str}),
        "contrib": pd.read_csv(TAB / "ranking_2026Q2_contributions.csv", dtype={"cnpj": str}),
        "test": pd.read_csv(TAB / "test_predictions_h1.csv", dtype={"cnpj": str}),
        "flow": pd.read_csv(TAB / "sample_flow.csv"),
        "summary": json.loads((TAB / "summary.json").read_text()),
    }


def metric(mc: pd.DataFrame, h: int, model: str, col: str) -> float:
    return float(mc.loc[(mc["horizon"] == h) & (mc["model"] == model), col].iloc[0])


def headline(R: dict) -> dict:
    mc, hp = R["mc"], R["hp"]
    best = hp["1"]["best_model"]
    r = R["rates"]
    last_q = r["q"].max()
    allseg = r[(r["seg"] == 0)].set_index("q")["dr_c"]
    b = R["boot"]
    bh = b[(b["horizon"] == 1) & (b["a"] == "hgb") & (b["b"] == "ols")].iloc[0]
    bp = b[(b["horizon"] == 1) & (b["a"] == best) & (b["b"] == "persistence")].iloc[0]
    return {
        "best": best,
        "BEST_PT": MODEL_PT[best],
        "LASTQ": qlabel(last_q),
        "DR_LAST": pct(allseg[last_q]),
        "DR_FIRST": pct(allseg[r["q"].min()]),
        "RMSE_BEST": br(metric(mc, 1, best, "rmse_pp")),
        "RMSE_PERS": br(metric(mc, 1, "persistence", "rmse_pp")),
        "RMSE_OLS": br(metric(mc, 1, "ols", "rmse_pp")),
        "RMSE_HGB": br(metric(mc, 1, "hgb", "rmse_pp")),
        "RMSE_HGBCAT": br(metric(mc, 1, "hgb_cat", "rmse_pp")),
        "RMSE_BEST4": br(metric(mc, 4, hp["4"]["best_model"], "rmse_pp")),
        "RMSE_PERS4": br(metric(mc, 4, "persistence", "rmse_pp")),
        "BEST4_PT": MODEL_PT[hp["4"]["best_model"]],
        "GAIN": br(100 * (1 - metric(mc, 1, best, "rmse_pp") / metric(mc, 1, "persistence", "rmse_pp")), 0),
        "CAP_BEST": pct(metric(mc, 1, best, "top_decile_capture"), 0),
        "CAP_PERS": pct(metric(mc, 1, "persistence", "top_decile_capture"), 0),
        "SP_BEST": br(metric(mc, 1, best, "spearman")),
        "HGB_OLS": br(bh["rmse_diff_pp"]), "HGB_OLS_LO": br(bh["ci_low"]), "HGB_OLS_HI": br(bh["ci_high"]),
        "BP": br(bp["rmse_diff_pp"]), "BP_LO": br(bp["ci_low"]), "BP_HI": br(bp["ci_high"]),
        "N_TRAIN": br(hp["1"]["n_train"], 0), "N_TEST": br(hp["1"]["n_test"], 0),
        "N_RANK": br(len(R["rank"]), 0),
        "N_ADM": br(R["summary"]["checks"]["administrators"], 0),
        "N_ROWS": br(R["summary"]["checks"]["rows"], 0),
        "N_INC": br(R["summary"]["checks"]["inconsistent_rows"], 0),
        "TOP_FEAT": FEATURE_PT[R["imp"]["feature"].iloc[0]],
    }


def page_data(R: dict, H: dict) -> dict:
    r = R["rates"]
    quarters = sorted(r["q"].unique())
    rates = {}
    for s, g in r.groupby("seg"):
        g = g.set_index("q").reindex(quarters)
        rates[str(int(s))] = [None if pd.isna(v) else round(float(v), 5) for v in g["dr_c"]]
    t = R["test"]
    test = {"y": [round(float(v), 5) for v in t["actual"]],
            "q": t["target_q"].tolist(),
            "n": t["name_latest"].tolist(), "s": t["seg"].astype(int).tolist()}
    for m in MODEL_PT:
        test[m] = [round(float(v), 5) for v in t[f"pred_{m}"]]
    mc = R["mc"]
    metrics = {m: {"rmse": metric(mc, 1, m, "rmse_pp"), "mae": metric(mc, 1, m, "mae_pp"),
                   "sp": metric(mc, 1, m, "spearman"), "cap": metric(mc, 1, m, "top_decile_capture")}
               for m in MODEL_PT}
    imp = [{"f": FEATURE_PT[f], "shap": round(float(a), 4), "perm": round(float(p), 4)}
           for f, a, p in zip(R["imp"]["feature"], R["imp"]["mean_abs_shap_pp"], R["imp"]["perm_importance_rmse_pp"])]
    rk = R["rank"]
    c = R["contrib"].rename(columns={"seg": "seg_contrib"}).rename(columns={"seg_code": "seg"})
    feats = [f for f in FEATURE_PT if f != "seg"]
    c = rk[["cnpj", "seg"]].merge(c, on=["cnpj", "seg"], how="left", validate="1:1")
    cells = []
    for i, row in rk.iterrows():
        cr = c.iloc[i]
        contrib = {**{f: float(cr[f]) for f in feats}, "seg": float(cr["seg_contrib"])}
        top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:5]
        cells.append({"r": int(row["rank"]), "n": row["name_latest"], "s": int(row["seg"]),
                      "c": int(row["contemp"]), "now": round(float(row["dr_c"]), 5),
                      "p": round(float(row["pred"]), 5),
                      "d": [[FEATURE_PT[k], round(100 * v, 3)] for k, v in top]})
    return {"quarters": quarters, "qlabels": [qlabel(q) for q in quarters], "segs": SEG_PT, "rates": rates,
            "test": test, "metrics": metrics, "models": MODEL_PT, "imp": imp, "cells": cells,
            "best": H["best"], "base": round(float(rk["base_value"].iloc[0]), 5)}


def check_against_results(D: dict, R: dict) -> None:
    """Recompute from the rounded embedded data what the page's JS shows, compare with results/."""
    import math
    y = D["test"]["y"]
    for m in MODEL_PT:
        p = D["test"][m]
        rmse = 100 * math.sqrt(sum((a - b) ** 2 for a, b in zip(y, p)) / len(y))
        assert abs(rmse - D["metrics"][m]["rmse"]) < 2e-3, (m, rmse)
    assert len(D["cells"]) == len(R["rank"])
    assert [c["r"] for c in D["cells"]] == list(range(1, len(D["cells"]) + 1))


def build() -> Path:
    R = read_results()
    H = headline(R)
    D = page_data(R, H)
    check_against_results(D, R)
    js = json.dumps(D, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    css = (SITE / "style.css").read_text(encoding="utf-8")
    tpl = (SITE / "template.html").read_text(encoding="utf-8")
    acc = R["summary"]["access_date"]
    repl = {**{k: v for k, v in H.items() if k.isupper()}, "CSS": css, "DATA": js, "AUTHOR": AUTHOR,
            "GITHUB": GITHUB, "DATE": f"{acc[8:10]}/{acc[5:7]}/{acc[:4]}"}
    for k, v in repl.items():
        tpl = tpl.replace(f"%%{k}%%", str(v))
    left = re.findall(r"%%[A-Z0-9_]+%%", tpl)
    assert not left, left
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(tpl, encoding="utf-8")
    (OUT.parent / ".nojekyll").touch()
    return OUT


if __name__ == "__main__":
    out = build()
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
