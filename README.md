# Predicting default in Brazilian consortium groups from Central Bank open data

**[Página do projeto](https://romulohsp21.github.io/consortium-default-risk/)** (painel interativo e métodos, em português)

> **Disclaimer.** Educational analysis of public regulatory data. Predicted risks and rankings are
> **model output, not a credit opinion** about any administrator, and not investment advice.

Inspired by a real problem I worked on at a fintech startup: reading the public Central Bank data on
*consórcio* administrators to see where quota holders stop paying after they receive their credit.
This repo is an open, machine-learning version of that problem, built only from public data.

## Question

A *consórcio* is a Brazilian pooled-savings scheme. Members of a group pay monthly instalments, and
each month some members are *contemplated* (receive the credit) by lottery or bid. A contemplated
member still owes the remaining instalments, so **contemplated quotas in default** are the scheme's
credit risk.

At the level of *administrator × segment* (real estate, cars, motorcycles, heavy vehicles, other
goods, travel), can lagged public characteristics predict **next quarter's contemplated default
rate** out of time, better than carrying today's rate forward? Does gradient boosting beat a linear
model, and what drives the predictions?

## Data

All data are real and public. `src/download.py` downloads them into `data/raw/` (git-ignored, ~30 MB).
**Access date: 2026-12-30.** No synthetic data are used.

| Source | URL |
|---|---|
| Banco Central do Brasil, *Consórcios – Banco de dados*, "Dados Consolidados" (page) | https://www.bcb.gov.br/fis/consorcios/port/consorcio_banco_de_dados.asp?frame=1 |
| Monthly zip, Jan 2015 – May 2026 (137 files) | `https://www.bcb.gov.br/Fis/Consorcios/Port/BD/AAAAMMConsorcios.zip` |

Only `AAAAMMSegmentos_Consolidados.csv` inside each zip is used: one row per administrator (8-digit
CNPJ root) × segment × month. **120,508 rows, 194 administrators, 6 segments.** The field
dictionary (`Significado_dos_campos_e_metricas.xlsx`) ships in every zip. Every field used is listed
in [`docs/design.md`](docs/design.md#22-fields-used-names-as-in-the-file): contemplated and
non-contemplated active quotas, contemplated and non-contemplated quotas in default (arrears of at
least one monthly amortisation), excluded quotas, paid-off quotas, quotas with credit pending use,
quotas sold and contemplated in the month, active groups and the administration fee.

**Not public, so dropped:** contemplation by lottery vs bid, quota-holder or loan-level data, credit
values at segment level, and default *flows* (the files report stocks).

## Method

The question, target, features, split, models and metrics were written in
[`docs/design.md`](docs/design.md) **before any model was fitted**. Two later changes are recorded
there and labelled: an integrity rule added after the data checks (section 10) and the SHAP-related
change to the boosting model (section 11).

* **Panel.** Quarter-end months (Mar/Jun/Sep/Dec), 2015Q1–2026Q1. Monthly flows (sales,
  contemplations) are summed over each quarter. Integrity checks: one row per key; active =
  contemplated + non-contemplated = in good standing + defaulting (contemplated) + defaulting (not
  contemplated). 222 monthly rows that break the identity by more than max(1 quota, 1%) or report more
  defaults than quotas are excluded.
* **Target.** `y(t+1) = contemplated quotas in default / contemplated active quotas` in the next
  quarter, for cells with ≥ 100 contemplated quotas (primary, h = 1; secondary, h = 4).
* **Features** (all at quarter *t* or earlier): current rate and its lags at t−1 and t−4, the
  non-contemplated default rate, exclusion rate, log size, annual growth, sales and contemplations in
  the quarter, share contemplated, share paid off, credit pending, administration fee, quotas per
  group, the administrator's concentration across segments (HHI), its market share in the segment,
  the segment-wide default rate, and the segment.
* **Out-of-time split.** Train on target quarters ≤ 2025Q1 (10,327 observations at h = 1); test on
  the next four quarters, 2025Q2–2026Q1 (1,157 observations). Hyper-parameters by expanding-window
  time-series CV (validate on one year at a time, 2021–2024).
* **Models.** Persistence (`ŷ = y(t)`), OLS with administrator-clustered standard errors, Lasso, and
  `HistGradientBoostingRegressor`. Explanation with TreeSHAP and permutation importance.
* **Ranking.** All models are refitted on every observed target and predict 2026Q2 from 2026Q1
  features. The ranking uses the model with the lowest out-of-time RMSE (pre-registered rule).

## Headline results

![Default rate by segment](results/figures/fig1_default_rate_by_segment.png)

**1. Default among contemplated quotas is high and persistent.** Across all segments it was 11.0% in
2015Q1 and 9.4% in 2026Q1 ([table](results/tables/default_rate_by_segment_quarter.md)). Real estate is
lowest (5.7% in 2026Q1); other durable goods (16.1%), motorcycles and travel services (11.6% each) are
highest.

**2. Out of time, the models beat persistence only modestly, and boosting does not beat the linear
models** ([table](results/tables/model_comparison.md), [bootstrap](results/tables/bootstrap_rmse_differences.md)):

| h = 1 quarter, test 2025Q2–2026Q1 | RMSE (pp) | MAE (pp) | Spearman | Top-decile capture |
|---|---|---|---|---|
| Persistence (naive) | 2.24 | 1.43 | 0.941 | 88% |
| OLS | 2.15 | 1.39 | 0.945 | 90% |
| **Lasso** | **2.15** | **1.37** | **0.946** | **91%** |
| Gradient boosting | 2.16 | 1.39 | 0.944 | 90% |
| Gradient boosting, categorical segment (pre-registered spec) | 2.15 | 1.39 | 0.944 | 90% |

* Lasso cuts RMSE by about 4% relative to persistence; the 95% cluster-bootstrap interval of the
  difference is [−0.18, −0.03] pp, so the gain is small but not zero.
* Boosting − OLS = +0.01 pp, 95% interval [−0.05, 0.07]: **no evidence that boosting helps** here.
* At h = 4 quarters: persistence 3.32 pp, Lasso 3.14 pp, boosting 3.16 pp (categorical version 3.10 pp).
  The model order is not stable across horizons, which is another sign that differences are noise.
* Top-decile capture is the share of the riskiest 10% of cells in a quarter that the model also puts
  in its top 10%.

**3. What drives the predictions.** In the boosting model, mean |SHAP| is 3.9 pp for the current rate,
1.0 pp for the rate a quarter ago and 0.4 pp for a year ago; every other feature is below 0.25 pp
([table](results/tables/feature_importance_h1.md)). In OLS ([coefficients](results/tables/ols_coefficients_h1.md),
standardised features) the lags carry the signal. A larger contemplated share and more credit pending
use go with slightly lower next-quarter default, but these effects are small.

**4. Ranking for 2026Q2** ([top 20](results/tables/ranking_2026Q2_top20.md),
[all 292 cells](results/tables/ranking_2026Q2.csv)). Lasso output; mostly small administrators in real
estate, heavy vehicles and other goods with current rates of about 26–45%. The ranking mostly restates
current default: the top drivers of every top-20 cell are the current rate and its lag.
*Model output, not a credit opinion.*

## Limitations

* **The target is a stock, not a flow.** It is the share of contemplated active quotas in arrears,
  not new defaults, losses or recoveries. The data count quotas, not money.
* **Strong persistence.** Little is left to predict once today's rate is known. Linear and boosting
  models tie within bootstrap noise, and four test quarters is a short window.
* **The SHAP change.** TreeSHAP (shap 0.51) does not reproduce predictions of a
  `HistGradientBoostingRegressor` with a native categorical feature. The boosting model used for SHAP
  and the headline therefore encodes the segment as 0/1 dummies. The pre-registered categorical version
  is still reported (RMSE 2.15 pp at h = 1, 3.10 pp at h = 4).
* **Missing public detail.** There is no public split of contemplations by lottery vs bid, no
  quota-holder data and no credit values at segment level. Everything is aggregated by administrator ×
  segment.
* **Data quality.** 222 monthly rows break the quota identity and are excluded. Administrator names are
  the BCB short names (some truncated). The BCB republishes files, so pinned row counts in the tests may
  need updating. The 2014 reporting change (Carta Circular 3.679) is avoided by starting in 2015.
* **Selection.** Cells with fewer than 100 contemplated quotas are dropped. Administrators that exit
  leave the sample, and exits may be related to default.
* **Linear contributions are clipped.** Linear features are clipped to the training 1st–99th
  percentiles, so for extreme cells (current rate above ~40%) the linear prediction is pulled toward
  the centre.
* **Descriptive, not causal.** Coefficients and SHAP values describe associations in the data, not
  effects of changing any characteristic.

## Study guide (about one week)

Free course: *Statistical Learning with Python*, Stanford Online, taught by Trevor Hastie and Robert
Tibshirani (videos on YouTube and edX). Book: James, Witten, Hastie, Tibshirani & Taylor (2023),
*An Introduction to Statistical Learning with Applications in Python* (ISLP, free PDF at statlearning.com).

| Day | Step in this repo | Read / watch |
|---|---|---|
| 1 | `src/download.py`, `src/panel.py`: data, identities, quarterly panel | `docs/design.md` sections 1–3 and 10; the BCB field dictionary |
| 2 | `src/features.py`: lags, target, no look-ahead (`tests/test_features.py`) | ISLP ch. 2 (setting), ch. 3.1–3.3 |
| 3 | OLS in `src/models.py` (`fit_all`, clustered SEs) | **ISLP ch. 3 Linear Regression** |
| 4 | Out-of-time split and time-series CV (`split`, `cv_folds`, `tune`); cluster bootstrap (`bootstrap_diff`) | **ISLP ch. 5 Resampling Methods** (CV, bootstrap) |
| 5 | Lasso and the α grid (`LASSO_GRID`) | **ISLP ch. 6 Linear Model Selection and Regularization** (6.2) |
| 6 | Gradient boosting (`HGB_GRID`) | **ISLP ch. 8 Tree-Based Methods** (8.2.3 boosting) |
| 7 | SHAP and permutation importance (`src/explain.py`), ranking in `run_all.py` | Lundberg & Lee (2017) |

Interview checklist: why persistence is the right baseline; why a random split would leak
(the same cell sits in neighbouring quarters); why the bootstrap resamples administrators, not rows;
how to read the result that boosting does not help.

## Reproduce

```bash
pip install -r requirements.txt      # Python 3.11
python run_all.py && python -m pytest -q && python site/build_site.py
```

`run_all.py` downloads what is missing (137 files, ~30 MB), then rebuilds every file in `results/` in
about 4 minutes (mostly hyper-parameter search). Delete `data/raw/` to force a fresh download.

**Layout.**
* `src/`: `config` (URLs, fields, design constants), `download`, `panel` (reading + integrity checks),
  `features`, `models` (split, CV, fitting, metrics, bootstrap), `explain` (SHAP, permutation importance,
  linear contributions), `descriptives` (figures), `mdtable`.
* `results/tables` (CSV + MD), `results/figures`, `results/run_log.txt`.
* `tests/`: row counts, duplicates and quota identities; no look-ahead (scrambling the future leaves past
  features unchanged); exact lag alignment; the out-of-time split; metrics recomputed from saved
  predictions; additivity of SHAP and linear contributions; the page build and slim-page checks.
* `site/build_site.py` + `site/template.html` → `docs/index.html` (GitHub Pages from `/docs`).

## References

* James, G., Witten, D., Hastie, T., Tibshirani, R., & Taylor, J. (2023). *An Introduction to
  Statistical Learning with Applications in Python*. Springer.
* Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal
  Statistical Society, Series B*, 58(1), 267–288.
* Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of
  Statistics*, 29(5), 1189–1232.
* Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions.
  *Advances in Neural Information Processing Systems 30*.
* Banco Central do Brasil. *Consórcios – Banco de dados*. Accessed 2026-12-30.

## License and how this was built

Code under the MIT License (see `LICENSE`). Code and text were drafted with an AI assistant (Claude)
under the author's direction; the author defined the questions and directed the work.
