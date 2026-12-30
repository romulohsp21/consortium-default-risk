"""End-to-end pipeline: download -> panel -> features -> models -> evaluation -> SHAP -> ranking -> page.

Usage:  python run_all.py
Raw files are cached in data/raw/ (delete the folder to force a fresh download).
"""
from __future__ import annotations

import json
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src import descriptives, download, explain, features, panel  # noqa: E402
from src import models as M  # noqa: E402
from src.mdtable import to_md  # noqa: E402


def save(df: pd.DataFrame, name: str, floatfmt: str = ".4f", index: bool = False) -> None:
    df.to_csv(C.TAB / f"{name}.csv", index=index)
    (C.TAB / f"{name}.md").write_text(to_md(df, floatfmt, index=index), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    for d in (C.RAW, C.PROCESSED, C.FIG, C.TAB):
        d.mkdir(parents=True, exist_ok=True)
    print("[1/7] download (cached files are reused)")
    man = download.download_all()
    print("[2/7] monthly panel + integrity checks")
    m, q, chk = panel.run()
    print("  ", chk)
    print("[3/7] features and targets")
    f = features.build(q)
    ff = f.copy()
    ff["q"] = ff["q"].astype(str)
    ff.to_parquet(C.PROCESSED / "features.parquet", index=False)
    flow = features.sample_flow(f)
    save(flow, "sample_flow")
    print(flow.to_string(index=False))
    rates = descriptives.segment_rates(q)
    save(rates, "default_rate_by_segment_quarter")
    descriptives.figure_rates(rates)

    print("[4/7] tune + fit + evaluate out of time")
    metrics, boots, hps, preds = [], [], {}, {}
    fitted = {}
    for h in C.HORIZONS:
        s = features.model_sample(f, h)
        train, test = M.split(s, h)
        assert train[f"target_q_h{h}"].max() < test[f"target_q_h{h}"].min()
        hp = M.tune(train, h)
        hp["lasso_cv"].to_csv(C.TAB / f"cv_lasso_h{h}.csv", index=False)
        hp["hgb_cv"].to_csv(C.TAB / f"cv_hgb_h{h}.csv", index=False)
        hp["hgb_cat_cv"].to_csv(C.TAB / f"cv_hgb_cat_h{h}.csv", index=False)
        mods = M.fit_all(train, h, hp)
        pred = M.predict(mods, test)
        ev = M.evaluate(test, pred, h)
        metrics.append(ev)
        best = ev[ev["model"].isin(["ols", "lasso", "hgb"])].sort_values("rmse_pp").iloc[0]["model"]
        boots += [M.bootstrap_diff(test, pred, h, "hgb", "ols"), M.bootstrap_diff(test, pred, h, best, "persistence"),
                  M.bootstrap_diff(test, pred, h, "hgb", "persistence")]
        hps[h] = {"lasso_alpha": hp["alpha"], "hgb": hp["hgb"], "hgb_cat": hp["hgb_cat"], "best_model": best,
                  "n_train": len(train), "n_test": len(test),
                  "train_target_quarters": [train[f"target_q_h{h}"].min(), train[f"target_q_h{h}"].max()],
                  "test_target_quarters": [test[f"target_q_h{h}"].min(), test[f"target_q_h{h}"].max()]}
        out = test[["cnpj", "name_latest", "seg", "q", f"target_q_h{h}", f"y_h{h}", "contemp"]].copy()
        out["q"] = out["q"].astype(str)
        out = out.rename(columns={f"target_q_h{h}": "target_q", f"y_h{h}": "actual"})
        out = pd.concat([out, pred.add_prefix("pred_")], axis=1)
        out.to_csv(C.TAB / f"test_predictions_h{h}.csv", index=False)
        preds[h] = (test, pred)
        fitted[h] = (mods, train, test)
        save(M.ols_table(mods["ols"], mods["prep"].transform(train.head(1)).columns), f"ols_coefficients_h{h}")
        descriptives.figure_models(test, pred, h, M.MAIN_MODELS, M.MODEL_LABEL)
        print(ev.to_string(index=False))
    metrics = pd.concat(metrics, ignore_index=True)
    save(metrics, "model_comparison")
    save(pd.DataFrame(boots), "bootstrap_rmse_differences")
    (C.TAB / "hyperparameters.json").write_text(json.dumps(hps, indent=1))

    print("[5/7] SHAP + permutation importance (h = 1, test set)")
    mods, train, test = fitted[1]
    sv, base = explain.shap_values(mods["hgb"], test)
    imp = explain.importance_table(mods["hgb"], test, test["y_h1"], sv)
    save(imp, "feature_importance_h1")
    descriptives.figure_importance(imp)
    shp = pd.DataFrame(sv, columns=explain.FEAT_ALL, index=test.index)
    vals = test[C.FEATURES + ["seg"]]
    dep = pd.concat([vals.add_prefix("x_"), shp.add_prefix("shap_")], axis=1)
    dep.insert(0, "target_q", test["target_q_h1"])
    dep.to_csv(C.TAB / "shap_test_h1.csv", index=False)
    print(imp.head(8).to_string(index=False))

    print("[6/7] refit on all observed targets, rank cells for 2026Q2 (features at 2026Q1)")
    s_all = features.model_sample(f, 1)
    best = hps[1]["best_model"]
    hp = {"alpha": hps[1]["lasso_alpha"], "hgb": hps[1]["hgb"], "hgb_cat": hps[1]["hgb_cat"]}
    mods_all = M.fit_all(s_all, 1, hp)
    fx = features.model_sample(f, 1, with_target=False)
    fx = fx[fx["q"] == pd.Period(C.FORECAST_FROM)].copy()
    pf = M.predict(mods_all, fx)
    if best == "hgb":
        contrib, base, _ = explain.shap_values(mods_all["hgb"], fx) + (None,)
    else:
        contrib, base, _ = explain.linear_contributions(mods_all, best, fx)
    drivers = explain.top_drivers(contrib)
    rk = fx[["cnpj", "name_latest", "seg", "contemp", "active", "dr_c"]].copy()
    rk["segment"] = rk["seg"].map(C.SEGMENTS)
    for mname in M.MAIN_MODELS:
        rk[f"pred_{mname}"] = pf[mname].to_numpy()
    rk["model_used"] = best
    rk["pred"] = pf[best].to_numpy()
    rk["base_value"] = base
    for i in range(3):
        rk[f"driver{i + 1}"] = [d[i][0] for d in drivers]
        rk[f"driver{i + 1}_pp"] = [100 * d[i][1] for d in drivers]
    rk = rk.sort_values("pred", ascending=False).reset_index(drop=True)
    rk.insert(0, "rank", np.arange(1, len(rk) + 1))
    rk.to_csv(C.TAB / "ranking_2026Q2.csv", index=False)
    # full contribution matrix for the page lookup
    cdf = pd.DataFrame(contrib, columns=explain.FEAT_ALL, index=fx.index)
    cdf.insert(0, "cnpj", fx["cnpj"])
    cdf.insert(1, "seg_code", fx["seg"])
    cdf.to_csv(C.TAB / "ranking_2026Q2_contributions.csv", index=False)
    top = rk.head(20)[["rank", "name_latest", "segment", "contemp", "dr_c", "pred", "driver1", "driver2"]].copy()
    top["dr_c"] = (100 * top["dr_c"]).round(1)
    top["pred"] = (100 * top["pred"]).round(1)
    top = top.rename(columns={"name_latest": "administrator", "contemp": "contemplated quotas",
                              "dr_c": "default rate 2026Q1 (%)", "pred": "predicted 2026Q2 (%)"})
    (C.TAB / "ranking_2026Q2_top20.md").write_text(
        "Model output, not a credit opinion. Model: " + M.MODEL_LABEL[best] + ".\n\n" + to_md(top, ".1f", index=False),
        encoding="utf-8")

    print("[7/7] summary")
    summary = {"access_date": man.get("accessed"), "checks": chk, "hyperparameters": hps,
               "first_month": m["date"].min().strftime("%Y-%m"), "last_month": m["date"].max().strftime("%Y-%m")}
    (C.TAB / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(metrics.to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
