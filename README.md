# BEA PCE Fisher Price Index Forecasting

Streamlit app for a USU forecasting project. Fits six methods to annual BEA PCE
Fisher Price Index series (1959–2025), compares them out-of-sample in a "horse
race," and projects each series ten years forward.

## Top-level findings

Across all 78 series and 28,680 rolling-origin forecasts (RMSE in log space,
lower is better):

| method | RMSE | beats the naive benchmark on |
|---|---|---|
| **ARDL** | **0.0554** | **85%** of series |
| AutoETS | 0.0602 | 82% |
| AutoARIMA | 0.0604 | 74% |
| OLS | 0.0643 | 64% |
| Naive RW+drift | 0.0719 | — (the benchmark) |
| Theta | 0.0739 | 41% |

- **ARDL wins overall** — it beats OLS on 62% of series and the naive random walk
  on 85%.
- **ARDL is uniquely robust to the 2020+ inflation shock.** Its error rises only
  +3% from the calm era into the shock, versus +37% for AutoARIMA and +35% for
  AutoETS — both of which drop *below* the naive benchmark during it.
- **Headline:** on these persistent, strongly-trending price indices, better
  univariate extrapolation buys almost nothing. Theta — the M3 Competition winner —
  essentially reproduces the random walk (0.99 correlation between their errors).
  The gains come from *outside information*: ARDL is the only method contributing
  genuinely new signal (0.58 error correlation with naive, the lowest of any
  method), through the exogenous PCE path and the structural-break dummies.

**Caveat for any writeup:** OLS and ARDL are *conditional* — they receive the
actual PCE path over the forecast window, so part of ARDL's edge (especially in
the shock) reflects that information advantage, not model skill alone. The app
marks these two methods.

## Methods

0. **Naive RW+drift** — `log y_t = log y_{t-1} + μ`. The benchmark; every method must beat it to justify its complexity.
1. **OLS** — `log y_t = β₀ + β₁ log y_{t-1} + β₂ log y_{t-2} + β₃ log pce_t`
2. **ARDL** — stationarity-aware (ADF / KPSS / Lee–Strazicich), PELT structural breaks, BIC-selected AR and distributed-lag orders, Breusch–Godfrey check.
3. **AutoARIMA**, **AutoETS**, **Dynamic Optimized Theta** (statsforecast)
6. **LightGBM** (mlforecast, lags 1–3, first-differenced target)

LSTM was removed — it was the weakest method (beaten on every series by both OLS
and ARDL), and its `torch` dependency was most of the install size and a frequent
Streamlit Cloud build failure. See git history to restore it.

## App modes

| | one series | all 78 series |
|---|---|---|
| **one method** | Single Model | — |
| **all methods** | Horse Race | Summary |

Horse Race and Summary each offer two **evaluation bases**:

- **Fixed** — the 2024–25 backtest (2 observations; fast but noisy — one unusual
  year can decide the winner).
- **Rolling** — expanding-origin replay, ~31 origins per series. Far more
  reliable; the findings above use it. Results are split by calm / shock era, and
  the app flags when the ranking changes between them.

Every mode also renders the 10-year projection (2026–2035), with full-sample and
post-1980 trend lines for reference.

## Methodology notes

**PCE path (the OLS/ARDL exogenous regressor).** Both models take aggregate
`log pce`, so they need a path over the forecast window: **actual BEA PCE** for
the 2024–25 backtest — which is what makes that backtest *conditional* — and
**CBO** growth rates chained onto the BEA level for the 2026–2035 projection.
When the selected series *is* the PCE aggregate, the models forecast it directly.

**ARDL.** The AR order `p ∈ [1,4]` and PCE distributed-lag order `q ∈ [0,2]` are
chosen jointly by BIC (BIC picks `q ≥ 1` for ~¾ of series, so the distributed lag
earns its place). When a series tests non-stationary, the target *and every
regressor* are differenced together, so a level-shift dummy becomes a pulse and a
trend-shift dummy a step. Differencing status is shown in the app.

**Structural breaks.** PELT (`ruptures`) on standardized *growth rates* — this is
not Bai–Perron, which has no Python implementation. Penalty `3·log(n)`, chosen by
sweeping it against forecast accuracy (26% better median OOS RMSE than the naïve
default). Lee–Strazicich breaks from the unit-root test are displayed alongside
for comparison but do not enter the model.

## Layout

```
project/
├── app.py                    # Streamlit entrypoint
├── requirements.txt
├── packages.txt              # system libs for Streamlit Cloud (libgomp1)
├── bea_table_2_4_4U_annual.csv
├── cbo_projections.xlsx      # CBO PCE price index projections
└── app_modules/
    ├── data_loader.py        # BEA CSV loader + train/test split
    ├── cbo_loader.py         # CBO growth chained onto the BEA level
    ├── naive_forecaster.py   # random walk with drift (benchmark)
    ├── ols_forecaster.py     # OLS with supplied PCE path
    ├── ardl_forecaster.py    # full ARDL pipeline
    ├── nixtla_forecasters.py # auto_arima, auto_ets, theta, lightgbm
    ├── stationarity.py       # ADF / KPSS / Lee–Strazicich
    ├── breaks.py             # PELT on standardized growth + DU/DT dummies
    ├── horse_race.py         # single-series orchestrator
    ├── rolling_eval.py       # expanding-window evaluation
    ├── summary_eval.py       # cross-series aggregation
    ├── model_spec.py         # coefficient tables with inference
    ├── trends.py             # log-linear reference trends
    ├── metrics.py            # MAE / RMSE / alignment
    ├── series_list.py        # curated 78 PCE categories
    └── plots.py              # plotly charts
```

## Run

```bash
pip install -r requirements.txt
# macOS only: LightGBM needs the libomp runtime (not pip-installable)
brew install libomp        # or: conda install -c conda-forge llvm-openmp
streamlit run app.py
```

**Deploying to Streamlit Community Cloud:** set the Python version to **3.12** in
the app settings. The statsforecast wheel for Python 3.14 is broken and makes the
statsforecast methods fail on import.

## Data & split

- Annual, 1959–2025. Train ≤ 2023 (65 obs); test 2024–2025 (h = 2).
- 10-year forecast refits on the full sample and projects 2026–2035.
- All modeling and plotting is in log space.
- Most categories span 1959–2025; **Internet access (72) begins in 1987**. PCE is
  aligned to each series by date, not position.
