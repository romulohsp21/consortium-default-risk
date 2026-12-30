"""SHAP for the boosting model, permutation importance, and per-cell drivers (docs/design.md 8)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from . import config as C
from . import models as M

FEAT_ALL = C.FEATURES + ["seg"]


def shap_values(hgb, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    ex = shap.TreeExplainer(hgb)
    sv = ex.shap_values(M.hgb_matrix(X))
    base = float(np.ravel(ex.expected_value)[0])
    # additivity check: base + sum(SHAP) = prediction (before clipping)
    assert np.allclose(base + sv.sum(axis=1), hgb.predict(M.hgb_matrix(X)), atol=1e-6)
    k = len(C.FEATURES)
    return np.column_stack([sv[:, :k], sv[:, k:].sum(axis=1)]), base  # six segment dummies -> one 'seg' value


def importance_table(hgb, X: pd.DataFrame, y: pd.Series, sv: np.ndarray) -> pd.DataFrame:
    # the six segment dummies are permuted together as one feature group (same row shuffle)
    Xm = M.hgb_matrix(X)
    k = len(C.FEATURES)
    groups = [[j] for j in range(k)] + [list(range(k, Xm.shape[1]))]
    rng = np.random.default_rng(C.SEED)
    base_err = M.rmse(y, hgb.predict(Xm))
    imp = np.zeros((len(groups), 10))
    for r in range(10):
        for gi, cols in enumerate(groups):
            Xp = Xm.copy()
            Xp[:, cols] = Xm[rng.permutation(len(Xm))][:, cols]
            imp[gi, r] = M.rmse(y, hgb.predict(Xp)) - base_err

    class _PI:  # same fields as sklearn's permutation_importance result
        importances_mean, importances_std = imp.mean(1), imp.std(1)
    pi = _PI
    return pd.DataFrame({"feature": FEAT_ALL, "mean_abs_shap_pp": 100 * np.abs(sv).mean(0),
                         "perm_importance_rmse_pp": 100 * pi.importances_mean,
                         "perm_importance_sd_pp": 100 * pi.importances_std}
                        ).sort_values("mean_abs_shap_pp", ascending=False).reset_index(drop=True)


def linear_contributions(models: dict, name: str, X: pd.DataFrame) -> tuple[np.ndarray, float, list[str]]:
    """Exact additive contributions of a linear model: beta_j * (z_j - mean_train(z_j)).
    Standardised features have train mean 0, so the contribution is beta_j * z_j; dummies are centred
    on their train share and summed into one 'seg' contribution."""
    prep = models["prep"]
    Z = prep.transform(X)
    if name == "ols":
        beta = models["ols"].params.drop("const")
    else:
        beta = pd.Series(models["lasso"].coef_, index=Z.columns)
    centre = models["train_Z_mean"]
    contrib = (Z - centre) * beta
    seg_cols = [c for c in Z.columns if c.startswith("seg_")]
    out = np.column_stack([contrib[C.FEATURES].to_numpy(), contrib[seg_cols].sum(axis=1).to_numpy()])
    base = models["base_lin"][name]
    return out, base, FEAT_ALL


def top_drivers(contrib: np.ndarray, k: int = 3) -> list[list[tuple[str, float]]]:
    res = []
    for row in contrib:
        order = np.argsort(-np.abs(row))[:k]
        res.append([(FEAT_ALL[j], float(row[j])) for j in order])
    return res
