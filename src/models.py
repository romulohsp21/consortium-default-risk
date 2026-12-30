"""Models of docs/design.md section 6, the out-of-time split (5) and the metrics (7)."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso

from . import config as C

SEGS = sorted(C.SEGMENTS)
HGB_GRID = [dict(learning_rate=lr, max_leaf_nodes=ml, min_samples_leaf=ms, max_iter=mi)
            for lr, ml, ms, mi in itertools.product([0.03, 0.1], [15, 31], [20, 50], [200, 500])]
LASSO_GRID = np.logspace(-6, -1, 30)


# ----------------------------------------------------------------------------- split
def split(s: pd.DataFrame, h: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    tq = s[f"target_q_h{h}"]
    train = s[tq < C.TEST_FIRST].copy()
    test = s[(tq >= C.TEST_FIRST) & (tq <= C.TEST_LAST)].copy()
    return train, test


def cv_folds(train: pd.DataFrame, h: int):
    """Expanding window: validate on one calendar year of target quarters, train on earlier targets."""
    year = train[f"target_q_h{h}"].str[:4].astype(int)
    for y in C.CV_YEARS:
        yield (year < y).to_numpy(), (year == y).to_numpy()


# ----------------------------------------------------------------------------- linear design matrix
class LinearPrep:
    """Clip continuous features to train 1st-99th percentiles, standardise with train moments,
    add segment dummies (segment 3, cars, is the reference)."""

    def fit(self, X: pd.DataFrame):
        self.lo = X[C.FEATURES].quantile(0.01)
        self.hi = X[C.FEATURES].quantile(0.99)
        Z = X[C.FEATURES].clip(self.lo, self.hi, axis=1)
        self.mu, self.sd = Z.mean(), Z.std(ddof=0).replace(0, 1)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = (X[C.FEATURES].clip(self.lo, self.hi, axis=1) - self.mu) / self.sd
        for g in SEGS:
            if g != 3:
                Z[f"seg_{g}"] = (X["seg"] == g).astype(float)
        return Z


def _hgb(params, cat: bool = False) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="squared_error", l2_regularization=1.0, early_stopping=False,
                                         random_state=C.SEED, categorical_features=[len(C.FEATURES)] if cat else None,
                                         **params)


def hgb_matrix(X: pd.DataFrame, cat: bool = False) -> np.ndarray:
    """cat=True: segment as one categorical column (pre-registered spec, 'hgb_cat').
    cat=False: segment as six 0/1 dummies ('hgb'), which TreeSHAP explains exactly (design.md 11)."""
    if cat:
        seg = X["seg"].map({g: i for i, g in enumerate(SEGS)}).to_numpy(float)
        return np.column_stack([X[C.FEATURES].to_numpy(float), seg])
    dummies = np.column_stack([(X["seg"] == g).to_numpy(float) for g in SEGS])
    return np.column_stack([X[C.FEATURES].to_numpy(float), dummies])


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


# ----------------------------------------------------------------------------- fitting
def tune(train: pd.DataFrame, h: int) -> dict:
    y = train[f"y_h{h}"].to_numpy()
    folds = list(cv_folds(train, h))
    lasso_cv = []
    for a in LASSO_GRID:
        e = []
        for tr, va in folds:
            prep = LinearPrep().fit(train[tr])
            mdl = Lasso(alpha=a, max_iter=50_000).fit(prep.transform(train[tr]), y[tr])
            e.append(rmse(y[va], np.clip(mdl.predict(prep.transform(train[va])), 0, 1)))
        lasso_cv.append({"alpha": a, "cv_rmse": float(np.mean(e))})
    res = {"alpha": float(pd.DataFrame(lasso_cv).set_index("alpha")["cv_rmse"].idxmin()),
           "lasso_cv": pd.DataFrame(lasso_cv)}
    for key, cat in (("hgb", False), ("hgb_cat", True)):
        Xh = hgb_matrix(train, cat)
        rows = []
        for prm in HGB_GRID:
            e = []
            for tr, va in folds:
                mdl = _hgb(prm, cat).fit(Xh[tr], y[tr])
                e.append(rmse(y[va], np.clip(mdl.predict(Xh[va]), 0, 1)))
            rows.append({**prm, "cv_rmse": float(np.mean(e))})
        hcv = pd.DataFrame(rows)
        best = hcv.loc[hcv["cv_rmse"].idxmin()].to_dict()
        res[key] = {k: (int(v) if k in ("max_leaf_nodes", "min_samples_leaf", "max_iter") else float(v))
                    for k, v in best.items() if k != "cv_rmse"}
        res[f"{key}_cv"] = hcv
    return res


def fit_all(train: pd.DataFrame, h: int, hp: dict) -> dict:
    y = train[f"y_h{h}"].to_numpy()
    prep = LinearPrep().fit(train)
    Z = prep.transform(train)
    ols = sm.OLS(y, sm.add_constant(Z)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(train["cnpj"])[0]})
    lasso = Lasso(alpha=hp["alpha"], max_iter=50_000).fit(Z, y)
    hgb = _hgb(hp["hgb"]).fit(hgb_matrix(train), y)
    hgb_cat = _hgb(hp["hgb_cat"], cat=True).fit(hgb_matrix(train, cat=True), y)
    return {"prep": prep, "ols": ols, "lasso": lasso, "hgb": hgb, "hgb_cat": hgb_cat, "train_Z_mean": Z.mean(),
            "base_lin": {"ols": float(ols.fittedvalues.mean()), "lasso": float(lasso.predict(Z).mean())}}


def predict(models: dict, X: pd.DataFrame) -> pd.DataFrame:
    Z = models["prep"].transform(X)
    out = pd.DataFrame(index=X.index)
    out["persistence"] = X["dr_c"].to_numpy()
    out["ols"] = models["ols"].predict(sm.add_constant(Z, has_constant="add"))
    out["lasso"] = models["lasso"].predict(Z)
    out["hgb"] = models["hgb"].predict(hgb_matrix(X))
    out["hgb_cat"] = models["hgb_cat"].predict(hgb_matrix(X, cat=True))
    return out.clip(0, 1)


# ----------------------------------------------------------------------------- evaluation
MODELS = ["persistence", "ols", "lasso", "hgb", "hgb_cat"]
MAIN_MODELS = ["persistence", "ols", "lasso", "hgb"]
MODEL_LABEL = {"persistence": "Persistence (naive)", "ols": "OLS", "lasso": "Lasso", "hgb": "Gradient boosting",
               "hgb_cat": "Gradient boosting, categorical segment (pre-registered spec)"}


def ranking_metrics(y: pd.Series, p: pd.Series) -> tuple[float, float]:
    rho = float(spearmanr(y, p).statistic)
    k = max(1, int(np.ceil(0.10 * len(y))))
    top_true = set(y.sort_values(ascending=False).index[:k])
    top_pred = set(p.sort_values(ascending=False).index[:k])
    return rho, len(top_true & top_pred) / k


def evaluate(test: pd.DataFrame, pred: pd.DataFrame, h: int) -> pd.DataFrame:
    y = test[f"y_h{h}"]
    tq = test[f"target_q_h{h}"]
    rows = []
    for m in MODELS:
        rk = [ranking_metrics(y[tq == q], pred.loc[tq == q, m]) for q in sorted(tq.unique())]
        rows.append({"horizon": h, "model": m, "rmse_pp": 100 * rmse(y, pred[m]), "mae_pp": 100 * mae(y, pred[m]),
                     "spearman": float(np.mean([r[0] for r in rk])), "top_decile_capture": float(np.mean([r[1] for r in rk])),
                     "n_test": len(y), "n_quarters": tq.nunique()})
    return pd.DataFrame(rows)


def bootstrap_diff(test: pd.DataFrame, pred: pd.DataFrame, h: int, a: str, b: str) -> dict:
    """RMSE(a) - RMSE(b), in pp, with a cluster bootstrap over administrators (design 7)."""
    rng = np.random.default_rng(C.SEED)
    y = test[f"y_h{h}"].to_numpy()
    ea, eb = (y - pred[a].to_numpy()) ** 2, (y - pred[b].to_numpy()) ** 2
    codes, uniq = pd.factorize(test["cnpj"])
    idx = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    d = []
    for _ in range(C.N_BOOT):
        take = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        d.append(100 * (np.sqrt(ea[take].mean()) - np.sqrt(eb[take].mean())))
    point = 100 * (np.sqrt(ea.mean()) - np.sqrt(eb.mean()))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"horizon": h, "a": a, "b": b, "rmse_diff_pp": float(point), "ci_low": float(lo), "ci_high": float(hi)}


def ols_table(ols, names) -> pd.DataFrame:
    return pd.DataFrame({"term": ["const"] + list(names), "coef": ols.params.to_numpy(), "se": ols.bse.to_numpy(),
                         "p": ols.pvalues.to_numpy()})
