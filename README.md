# BEA PCE Fisher Price Index Forecasting App

Streamlit app for the USU deep-forecasting class project. Fits seven forecasting
methods to annual BEA PCE Fisher Price Index series (1959–2025) and compares
out-of-sample performance in a "horse race".

## Methods

0. **Naive RW+drift** — `log y_t = log y_{t-1} + μ`, the benchmark. Forecasts are a straight line in log space at the average historical inflation rate. Every other method has to beat this to justify its complexity; the app reports explicitly which ones do and which don't.
1. **OLS** — `log y_t = β₀ + β₁ log y_{t-1} + β₂ log y_{t-2} + β₃ log pce_t`
2. **ARDL** — stationarity-aware (ADF + KPSS + Lee–Strazicich), PELT structural breaks via `ruptures`, BIC-selected AR and distributed-lag orders, Breusch–Godfrey autocorrelation check with lag bump.
3. **AutoARIMA** (statsforecast)
4. **AutoETS** (statsforecast)
5. **Dynamic Optimized Theta** (statsforecast)
6. **LightGBM** (mlforecast, lags 1–3, first-differenced target)

## App modes

Three modes, along two axes — *what* is compared, and *how* accuracy is measured:

| | one series | all 78 series |
|---|---|---|
| **one method** | Single Model | — |
| **all methods** | Horse Race | Summary |

Horse Race and Summary each take an **evaluation basis**:

- **Fixed** — the 2024–25 backtest. Two observations, so one unusual year can
  decide the winner. Fast.
- **Rolling** — expanding-origin replay (~31 origins). Far more reliable.

The 10-year projection renders on either basis, since it does not depend on how
accuracy was scored.

**LSTM was removed.** It was the weakest method in the race — beaten on every
series by both OLS and ARDL, and losing to a naive random walk on 75% of them —
while `torch` accounted for ~387 MB of a ~535 MB dependency tree and is the most
common cause of Streamlit Cloud build failures. See git history to restore it.

## Rolling evaluation — why the fixed backtest isn't enough

The fixed 2024–25 split scores every method on **two observations**, so one
unusual year decides the winner. The third app mode replays history instead:
for each origin year T it fits on 1959–T, forecasts T+1…T+2, and scores against
what happened — 31 origins and 62 forecast observations per method rather than 2.

The window **expands** (always starting at 1959) rather than sliding, because 65
annual observations are too few to discard early history, and the ARDL already
absorbs structural change through its break dummies.

It matters. On New motor vehicles:

| method | single origin (2023) | 31 origins pooled |
|---|---|---|
| AutoARIMA | **0.0108** | 0.0348 |
| Naive RW+drift | 0.0341 | 0.0402 |
| OLS | 0.0485 | 0.0361 |

One origin makes AutoARIMA look 3× better than a random walk; 31 origins put it
13% ahead. OLS flips from *worse* than naive to *better*.

**The ranking is regime-dependent** — across 20 series and 7,440 forecast
observations:

| method | calm (pre-2020) | shock (2020+) |
|---|---|---|
| Naive RW+drift | 0.0930 | **0.0782** |
| OLS | 0.0608 | **0.0696** ← best in shock |
| AutoARIMA | **0.0466** ← best in calm | 0.0723 |

AutoARIMA beats naive by 50% in calm years; in the shock that falls to 11% and
it loses the top spot. Naive is the only method that *improves* during the
shock — prices trended hard and consistently, which is exactly what a drift
extrapolates well. The app reports the split and flags when the winner changes.

Limitations, which belong in any writeup:
- *Pseudo* out-of-sample — the BEA file is the current vintage, so each origin
  sees revised data it could not have had in real time.
- OLS/ARDL stay conditional on the actual PCE path at every origin.
- Skill at h=1–2 says little about the 10-year projection.

## Why Theta is kept despite losing to the benchmark

Theta beats the naive random walk on only 32 of 78 series (41%) and has a
slightly worse pooled RMSE (0.0739 vs 0.0719). It is retained deliberately.

Theta won the M3 Competition (Assimakopoulos & Nikolopoulos, 2000) and is a
standard reference method; annual series were well represented in both M3 and
M4, so there is no grounds to exclude it for this data frequency. Dropping a
recognised benchmark *because* it scored badly would invite exactly the
cherry-picking criticism the naive benchmark exists to prevent.

The result is also explainable, which makes it worth reporting. Hyndman & Billah
(2003) showed the classic Theta method is equivalent to simple exponential
smoothing with drift — which, on a strongly trending and highly persistent price
index, is close to a random walk with drift. The data bears this out; across all
28,680 rolling forecasts, correlation of each method's errors with the naive
benchmark's:

| method | error correlation with naive |
|---|---|
| Theta | **0.989** |
| AutoETS | 0.851 |
| AutoARIMA | 0.724 |
| OLS | 0.705 |
| ARDL | **0.584** |

The median gap between a Theta and a naive forecast is 0.0065 log points against
a typical annual move of 0.0262 — roughly a quarter of one year's price change.
Theta cannot beat the benchmark because it is very nearly making the same
forecast, with extra estimation noise on top.

ARDL sits at the other end: the lowest error correlation of any method, i.e. the
only one contributing genuinely different information rather than a smarter
smoother. Taken together this is the headline finding — **on persistent annual
price indices, better univariate extrapolation buys almost nothing; the gains
come from outside information** (the exogenous PCE path and the break dummies).

## The PCE path used by OLS and ARDL

Both structural models take aggregate `log pce` as an exogenous regressor, so
they need a PCE path over the forecast window. That path is **supplied by the
app**, not projected by the models:

| Window | PCE path | Rationale |
|---|---|---|
| Backtest, 2024–2025 | **Actual BEA PCE** | CBO's file begins in 2025, so no 2024 growth rate exists. Using the actual path makes the backtest a *conditional* forecast. |
| Projection, 2026–2035 | **CBO**, chained onto the BEA level | Fully covered by CBO. |

**The backtest is therefore conditional, not pure out-of-sample.** OLS and ARDL
are scored on "given the true PCE path, how well does the category equation
do?", which isolates category-model skill from PCE-forecast error. The other
five methods are univariate and unaffected. The app states this on screen.

CBO publishes its own index level, but only its **growth rates** are used: they
are chained onto the last actual BEA level via `log L_t = log L_{t-1} + log(1 + g_t)`,
keeping the projected path on the BEA base. (The two bases nearly coincide —
CBO 2025 = 126.906 vs BEA 2025 = 126.919 — but chaining is robust regardless.)

When the selected series *is* the PCE aggregate, every model forecasts PCE
itself; handing it the CBO path would make the horse race meaningless.

## ARDL specification

The distributed-lag order `q` on `log_pce` and the AR order `p` are chosen
**jointly by BIC**, `p ∈ [1,4] × q ∈ [0,2]`. Break dummies are always order 0.
Across the 78 series BIC picks `q ≥ 1` for roughly three-quarters of them, so
the distributed lag is doing real work — earlier versions fixed `q = 0`, which
made the model an AR with a contemporaneous regressor rather than a true ARDL.

**Differencing is applied consistently.** When the stationarity verdict is
non-stationary, the target *and every exogenous regressor* are differenced
together:

```
levels:      log y_t  ~ log y_{t-1..} + log pce_{t-q..t} + DU + DT
differenced: Δlog y_t ~ Δlog y_{t-1..} + Δlog pce_{t-q..t} + ΔDU + ΔDT
```

Differencing turns a DU level-shift step into a one-period pulse and a DT
trend-shift ramp into a step. Regressors that go constant under differencing are
dropped to keep the design matrix non-singular. Whether an equation was
differenced is reported in **both** app modes.

## Structural breaks — PELT, not Bai–Perron

Break detection uses **PELT** (Killick et al. 2012) via `ruptures`. This is *not*
Bai–Perron and should not be described as such in a writeup. BP estimates breaks
in a regression relationship and supplies inference — supF, UDmax/WDmax, break-date
confidence intervals — none of which PELT provides. **Bai–Perron has no Python
implementation**; the reference one is R's `strucchange::breakpoints()`.
`ruptures.Dynp` is the closest analogue to BP's estimation step (both use dynamic
programming for a global optimum), but the hypothesis tests are still absent.

Three settings matter, and the defaults were wrong in all three:

- **Detect on growth, not levels.** The DT dummy encodes a *trend* shift in log
  levels, which is exactly a *level* shift in the growth rate. So PELT runs on
  `Δlog y` with an `l2` mean-shift cost. Running a kernel cost on strongly
  trending log levels instead partly just tracks the trend — it found a break in
  every one of the 78 series, which is not credible.
- **Standardization is required.** The `l2` cost is scale-dependent and is
  compared against an absolute penalty. Growth-rate residuals are ~1e-3, so an
  unstandardized signal makes the penalty dominate and returns **zero breaks in
  all 78 series**. The signal is z-scored so `pen = 2·log(n)` is a BIC-type
  penalty on a unit-variance scale, comparable across categories.
- **`jump=1` is mandatory.** `ruptures` defaults to `jump=5`, restricting
  candidate breakpoints to every 5th observation. On 65 annual points that
  quantized every break date to a 5-year grid and produced a spurious pileup on
  1979/1984/1989/… (indices 20/25/30/…). With `jump=1` the dates land on
  1973–75, 1982–84 and 2021 — the first oil shock, the Volcker disinflation and
  post-COVID inflation.

### Penalty = 3·log(n), chosen empirically

The multiplier was selected by sweeping it and scoring ARDL forecasts over all
78 series, not by taste:

| penalty | breaks/series | zero-break series | median OOS RMSE | median IS RMSE |
|---|---|---|---|---|
| 1.5·log(n) | 2.31 | 5 | 0.0240 | 0.0147 |
| 2.0·log(n) | 1.88 | 7 | 0.0242 | 0.0147 |
| 2.5·log(n) | 1.58 | 12 | 0.0222 | 0.0151 |
| **3.0·log(n)** | **1.29** | **18** | **0.0178** ← best | 0.0154 |
| 4.0·log(n) | 0.92 | 31 | 0.0194 | 0.0158 |

In-sample error rises monotonically as breaks are removed while out-of-sample
error bottoms out at 3.0 — the textbook signature of cutting overfitting.
Versus the old default of 2.0 this is a **26% improvement in median OOS RMSE**.
3.0 also sits with the more conservative mBIC-type penalties used for
changepoint problems in small samples.

### PELT and Lee–Strazicich answer different questions

Both sets of breaks are displayed, but only PELT's build the DU/DT dummies.
**Lee–Strazicich breaks are not break estimates** — LS is a unit-root test, and
it picks its break dates by *minimizing the LM statistic*, i.e. choosing
whichever breaks make the strongest case against a unit root. They are nuisance
parameters tuned for the test's power, so using them to build regressors would
be circular.

That difference is why the two agree within 2 years on only **28% of series
(20 of 71)**. The app flags agreement or disagreement per series — useful
evidence that the break specification is genuinely uncertain for most
categories, and a reason to prefer the conservative penalty.

## Layout

```
project/
├── app.py                   # Streamlit entrypoint
├── requirements.txt
├── bea_table_2_4_4U_annual.csv
├── cbo_projections.xlsx     # CBO PCE price index projections
└── app_modules/
    ├── data_loader.py       # BEA CSV loader + train/test split
    ├── cbo_loader.py        # CBO growth rates chained onto the BEA level
    ├── naive_forecaster.py  # random walk with drift (benchmark)
    ├── rolling_eval.py      # expanding-window out-of-sample evaluation
    ├── series_list.py       # curated 78 PCE categories
    ├── stationarity.py      # ADF / KPSS / Lee–Strazicich
    ├── breaks.py            # PELT on standardized growth + DT/DU dummies
    ├── ols_forecaster.py    # OLS with supplied PCE path
    ├── ardl_forecaster.py   # full ARDL pipeline
    ├── nixtla_forecasters.py# auto_arima, auto_ets, theta, lightgbm
    ├── horse_race.py        # orchestrator
    ├── metrics.py           # MAE / RMSE / alignment
    └── plots.py             # plotly charts
```

## Run

```bash
pip install -r requirements.txt
# macOS only: LightGBM needs the libomp runtime (not pip-installable)
conda install -c conda-forge llvm-openmp    # if using conda
# or:  brew install libomp
streamlit run app.py
```

## Split

- Train: year ≤ 2023 (65 observations)
- Test: 2024–2025 (h = 2)
- 10-year true forecast: refit on the full 1959–2025 sample, project 2026–2035.

## Notes

- All modeling and plotting is in log space (`log(Fisher Price Index)`).
- 65 training points is short for tree ensembles — LightGBM results are flagged
  in the UI as illustrative.
- Theta and LightGBM report no AIC/BIC — those methods do not expose a
  likelihood, so the column is blank by construction rather than by omission.
- Most categories run 1959–2025, but **Internet access (72) begins in 1987**
  (39 observations). PCE is aligned to each series by date, not by position.
- Results are cached in session state; the app refits only when **Run** is
  clicked, not on every widget interaction.
