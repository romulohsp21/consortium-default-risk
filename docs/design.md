# Design document (written before any model was fitted)

Status: frozen on 2026-12-30, before any feature, model or metric was computed. The only things
inspected before writing this file were (a) the file layout and the official field dictionary
(`Significado_dos_campos_e_metricas.xlsx`, shipped inside every zip), and (b) one month
(March 2026) of the segment file, to check the column names and the quota identity in 2.3.
Anything added after results were seen is labelled **exploratory** in the code, tables and README.

> Educational analysis of public regulatory data. Predicted risks are **model output, not a
> credit opinion** about any administrator.

## 1. Question

A *consórcio* is a Brazilian pooled-savings scheme: members of a group pay monthly instalments and,
every month, some members are *contemplated* (receive the credit to buy the good) by lottery
(*sorteio*) or bid (*lance*). After contemplation the member still owes the remaining instalments,
so a contemplated member in arrears is the scheme's credit risk.

**Primary question.** At the level of *administrator × segment*, can lagged public characteristics
predict next quarter's **contemplated default rate**, out of time, better than simply carrying the
current rate forward? Does a gradient-boosting model beat a linear model, and which characteristics
drive the predictions?

**Secondary (pre-registered).** The same comparison at a 4-quarter horizon.

## 2. Data

### 2.1 Source

Banco Central do Brasil, *Consórcios – Banco de dados*, "Dados Consolidados" (monthly):
page `https://www.bcb.gov.br/fis/consorcios/port/consorcio_banco_de_dados.asp?frame=1`,
files `https://www.bcb.gov.br/Fis/Consorcios/Port/BD/AAAAMMConsorcios.zip`.
Each zip holds `AAAAMMSegmentos_Consolidados.csv` (one row per administrator × segment), group-level
files and the field dictionary. Only the segment file is used. Pinned range: **2015-01 to 2026-05**
(the latest month listed on the access date, 2026-12-30). 2015 is the first full year after the
reporting change of Carta Circular 3.679/2014 (effective March 2014), which the BCB flags as a
possible break in the "in good standing" counts.

### 2.2 Fields used (names as in the file)

| Field | Short name | Kind |
|---|---|---|
| `CNPJ_da_Administradora` (8-digit root) | `cnpj` | key |
| `#Nome_da_Administradora` | `name` | label (latest name per CNPJ) |
| `Data_base` (AAAAMM) | `date` | key |
| `Código_do_segmento` (1 real estate; 2 heavy vehicles, machinery, boats, aircraft; 3 cars and light vehicles; 4 motorcycles; 5 other durable goods; 6 travel services) | `seg` | key |
| `Taxa_de_administração` (% , quota-weighted mean) | `fee` | stock |
| `Quantidade_de_grupos_ativos` | `groups` | stock |
| `Quantidade_de_cotas_comercializadas_no_mês` | `sold` | monthly flow |
| `Quantidade_acumulada_de_cotas_ativas_contempladas` | `contemp` | stock |
| `Quantidade_de_cotas_ativas_não_contempladas` | `noncontemp` | stock |
| `Quantidade_de_cotas_ativas_contempladas_no_mês` | `contemp_m` | monthly flow |
| `Quantidade_de_cotas_ativas_em_dia` | `current` | stock |
| `Quantidade_de_cotas_ativas_contempladas_inadimplentes` | `contemp_def` | stock |
| `Quantidade_de_cotas_ativas_não_contempladas_inadimplentes` | `noncontemp_def` | stock |
| `Quantidade_de_cotas_excluídas` | `excluded` | stock |
| `Quantidade_de_cotas_ativas_quitadas` | `paid` | stock |
| `Quantidade_de_cotas_ativas_com_crédito_pendente_de_utilização` | `credit_pending` | stock |

Also read but not modelled: groups created/closed in the month, excluded quotas to be resold.
"Inadimplente" is defined by the BCB as arrears ≥ one monthly amortisation percentage.

### 2.3 Identities and integrity checks

* active quotas `active = contemp + noncontemp`;
* `active = current + contemp_def + noncontemp_def` (checked; a tolerance of 1 quota is allowed —
  three cells in March 2026 differ by one quota);
* `contemp_def ≤ contemp`, `noncontemp_def ≤ noncontemp`, all counts ≥ 0;
* one row per (`cnpj`, `seg`, `date`); 137 monthly files expected.

### 2.4 Not available in public data (dropped)

* **Contemplation by lottery vs bid** is not published in these files. The feature is dropped.
* **Quota-holder or loan-level data** and credit values at segment level are not public.
* **Default flows** (new defaults in the quarter) are not published; the target is a stock rate.

## 3. Unit, target, sample

* Unit: administrator (CNPJ root) × segment; frequency: quarter-end months (Mar, Jun, Sep, Dec).
  Monthly flows (`sold`, `contemp_m`) are summed over the three months of the quarter.
* **Target:** contemplated default rate `dr_c(t+h) = contemp_def / contemp` at quarter `t+h`,
  h = 1 (primary) and h = 4 (secondary).
* Eligible observation (t, cell): `contemp ≥ 100` at both t and t+h, and all features available
  (so the first feature quarter is 2016Q1 because of the 4-quarter lag).

## 4. Features (all measured at quarter t or earlier; nothing from t+1 on)

| Feature | Definition |
|---|---|
| `dr_c` | contemplated default rate at t |
| `dr_c_l1`, `dr_c_l4` | the same at t−1 and t−4 (NaN if not eligible then → row dropped) |
| `dr_nc` | non-contemplated default rate `noncontemp_def / noncontemp` |
| `excl_rate` | `excluded / (active + excluded)` |
| `log_active` | log active quotas |
| `growth_yoy` | log(active_t / active_{t−4}) |
| `sales_rate` | quotas sold in the quarter / active |
| `contemp_rate_q` | quotas contemplated in the quarter / active |
| `contemp_share` | `contemp / active` |
| `paid_share` | `paid / active` |
| `pending_share` | `credit_pending / contemp` |
| `fee` | administration fee (%) |
| `log_quotas_per_group` | log(active / groups) |
| `adm_hhi` | Herfindahl index of the administrator's active quotas across its six segments |
| `mkt_share` | administrator's share of all active quotas in the segment |
| `seg_dr_c` | segment-wide contemplated default rate at t (all administrators) |
| `seg` | segment (one-hot in linear models, categorical in boosting) |

For the linear models each continuous feature is clipped to its 1st–99th percentile **in the
training sample** (limits re-used on the test sample) and standardised with training means and SDs.

## 5. Out-of-time split and validation

* **Test:** observations whose *target* quarter is 2025Q2–2026Q1 (the last four observed quarters).
* **Train:** observations whose target quarter is ≤ 2025Q1. With h = 1 the last training feature
  quarter is 2024Q4; with h = 4 it is 2024Q1. No test target is ever seen in training.
* **Hyper-parameters** by expanding-window time-series CV inside the training set: four folds,
  each validating on one calendar year of target quarters (2021, 2022, 2023, 2024), trained on all
  earlier target quarters. Criterion: mean RMSE over folds.

## 6. Models

1. **Persistence (naive):** `ŷ = dr_c(t)`.
2. **OLS (econometric anchor):** all features + segment dummies; standard errors clustered by
   administrator; coefficients reported on standardised features for interpretation.
3. **Lasso:** same design matrix; α from the CV in section 5 over a log grid of 30 values.
4. **Gradient boosting:** `sklearn.ensemble.HistGradientBoostingRegressor`, squared-error loss,
   `seg` as a categorical feature, no early stopping, `random_state = 0`. Grid:
   `learning_rate ∈ {0.03, 0.1}`, `max_leaf_nodes ∈ {15, 31}`, `min_samples_leaf ∈ {20, 50}`,
   `max_iter ∈ {200, 500}`, `l2_regularization = 1.0`.

Predictions are clipped to [0, 1].

## 7. Evaluation (test set only)

* RMSE and MAE in percentage points, pooled over the four test quarters.
* Ranking, computed per test quarter and averaged: Spearman correlation between predicted and
  actual; **top-decile capture** = share of the cells in the actual top decile that are also in the
  predicted top decile.
* Uncertainty: 95% interval for the RMSE difference (boosting − OLS, and best model − persistence)
  from a cluster bootstrap that resamples administrators (1,000 draws, seed 0).
* The result is reported as it comes out. If boosting does not beat the linear models, that is the
  finding.

## 8. Explanation and ranking

* Boosting: SHAP values (TreeSHAP, Lundberg & Lee 2017) on the test set — mean |SHAP| per feature
  and a dependence view for the top features. Permutation importance on the test set as a check.
* **Ranking for the next quarter (2026Q2):** all models are refitted on every eligible observation
  with an observed target (target ≤ 2026Q1, same hyper-parameters), and predict 2026Q2 from features
  at 2026Q1. The ranking table uses the model with the lowest out-of-time RMSE at h = 1 among OLS,
  Lasso and boosting. Drivers per cell: SHAP values for boosting; for linear models the exact
  contributions `β_j (x_j − x̄_j)`. Wording is neutral: "model output, not a credit opinion".

## 9. Descriptives

Segment-wide contemplated default rate by quarter, 2015Q1–2026Q1 (sum of `contemp_def` over sum of
`contemp`, all administrators, no size filter); number of administrators and active quotas.

## 10. Addendum after the integrity checks (still before any model was fitted)

Running the checks of 2.3 on all 137 files (120,508 rows) found 438 rows where
`active ≠ current + contemp_def + noncontemp_def` by more than one quota (median gap 0.4% of active
quotas, some much larger) and 5 rows where defaulting quotas exceed the stock they belong to. Rule
added: a cell-month is **inconsistent** if `|gap| > max(1, 1% of active)` or a default count exceeds
its stock (222 rows). Inconsistent cell-quarters are excluded both as targets and as feature rows
(and the lag of an inconsistent quarter is treated as missing). Counts are reported in
`results/tables/sample_flow.csv`. No other change.

## 11. Deviation found after the first model run (labelled)

The first run showed that `shap.TreeExplainer` (shap 0.51) does **not** reproduce the predictions of a
`HistGradientBoostingRegressor` that uses a native categorical feature: base value + sum of SHAP
values differed from the prediction by up to about 1 (on a 0–1 scale) in a small simulation, so
SHAP values for that model would be wrong. Change: the boosting model used for the headline,
SHAP and the ranking (`hgb`) encodes the segment as six 0/1 dummies (numeric splits), for which the
additivity check `base + ΣSHAP = prediction` passes (asserted in the code). The pre-registered
categorical version is still fitted, tuned and evaluated with the same grid and reported as
`hgb_cat` in `results/tables/model_comparison.csv`, so the original specification is never hidden.
First-run out-of-time RMSE of the categorical version: 2.153 pp (h = 1) and 3.096 pp (h = 4).
For permutation importance the six dummies are permuted together as one feature.
