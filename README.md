# BEA PCE Fisher Price Index Forecasting App

Streamlit app for the USU deep-forecasting class project. Fits seven forecasting
methods to annual BEA PCE Fisher Price Index series (1959–2025) and compares
out-of-sample performance in a "horse race".

## Methods

1. **OLS** — `log y_t = β₀ + β₁ log y_{t-1} + β₂ log y_{t-2} + β₃ log pce_t` with PCE forecast via its own AR(2) first.
2. **ARDL** — stationarity-aware (ADF + KPSS + Lee–Strazicich), Bai–Perron breaks via `ruptures`, BIC-selected lag, Breusch–Godfrey autocorrelation check with lag bump.
3. **AutoARIMA** (statsforecast)
4. **AutoETS** (statsforecast)
5. **Dynamic Optimized Theta** (statsforecast)
6. **LightGBM** (mlforecast, lags 1–3, first-differenced target)
7. **LSTM** (neuralforecast)

## Layout

```
project/
├── app.py                   # Streamlit entrypoint
├── requirements.txt
├── bea_table_2_4_4U_annual.csv
└── app_modules/
    ├── data_loader.py       # BEA CSV loader + train/test split
    ├── series_list.py       # curated 78 PCE categories
    ├── stationarity.py      # ADF / KPSS / Lee–Strazicich
    ├── breaks.py            # ruptures Pelt + DT/DU dummies
    ├── ols_forecaster.py    # two-stage OLS
    ├── ardl_forecaster.py   # full ARDL pipeline
    ├── nixtla_forecasters.py# auto_arima, auto_ets, theta, lightgbm, lstm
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
- 65 training points is short for deep learning — LSTM and LightGBM results are
  flagged in the UI as illustrative.
- For non-PCE series, OLS and ARDL use `log pce_t` as an exogenous regressor and
  forecast PCE itself via an AR(2) OLS.
