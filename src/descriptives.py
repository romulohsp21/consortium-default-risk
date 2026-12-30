"""Segment-wide contemplated default rate over time (docs/design.md 9) and figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402


def segment_rates(q: pd.DataFrame) -> pd.DataFrame:
    d = q.copy()
    d["q"] = d["q"].astype(str)
    g = d.groupby(["q", "seg"]).agg(contemp=("contemp", "sum"), contemp_def=("contemp_def", "sum"),
                                    active=("active", "sum"),
                                    administrators=("cnpj", lambda s: s[d.loc[s.index, "active"] > 0].nunique()))
    g["dr_c"] = g["contemp_def"] / g["contemp"]
    tot = d.groupby("q").agg(contemp=("contemp", "sum"), contemp_def=("contemp_def", "sum"), active=("active", "sum"),
                             administrators=("cnpj", lambda s: s[d.loc[s.index, "active"] > 0].nunique()))
    tot["dr_c"] = tot["contemp_def"] / tot["contemp"]
    tot["seg"] = 0
    out = pd.concat([g.reset_index(), tot.reset_index()], ignore_index=True)
    out["segment"] = out["seg"].map({0: "All segments", **C.SEGMENTS})
    return out.sort_values(["seg", "q"]).reset_index(drop=True)


def figure_rates(r: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for s, g in r.groupby("seg"):
        x = pd.PeriodIndex(g["q"], freq="Q").to_timestamp()
        ax.plot(x, 100 * g["dr_c"], lw=2.4 if s == 0 else 1.3, color="black" if s == 0 else None,
                label=g["segment"].iloc[0])
    ax.set_ylabel("Contemplated quotas in default, %")
    ax.set_title("Contemplated default rate by segment, 2015Q1-2026Q1 (BCB consortium data)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(C.FIG / "fig1_default_rate_by_segment.png", dpi=150)
    plt.close(fig)


def figure_models(test: pd.DataFrame, pred: pd.DataFrame, h: int, models: list[str], labels: dict) -> None:
    y = 100 * test[f"y_h{h}"]
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4), sharex=True, sharey=True)
    for ax, m in zip(axes, models):
        ax.scatter(y, 100 * pred[m], s=6, alpha=.4)
        lim = [0, max(y.max(), 100 * pred[m].max())]
        ax.plot(lim, lim, color="grey", lw=1)
        ax.set_title(labels[m])
        ax.set_xlabel("actual, %")
    axes[0].set_ylabel("predicted, %")
    fig.suptitle(f"Out-of-time test (target quarters {C.TEST_FIRST}-{C.TEST_LAST}), h = {h}")
    fig.tight_layout()
    fig.savefig(C.FIG / f"fig2_actual_vs_predicted_h{h}.png", dpi=150)
    plt.close(fig)


def figure_importance(imp: pd.DataFrame) -> None:
    d = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(d["feature"], d["mean_abs_shap_pp"])
    ax.set_xlabel("mean |SHAP value|, percentage points")
    ax.set_title("Gradient boosting (h = 1): feature importance on the test set")
    fig.tight_layout()
    fig.savefig(C.FIG / "fig3_shap_importance.png", dpi=150)
    plt.close(fig)
