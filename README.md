# Solar Power Forecasting: LSTM vs Transformer vs Mamba-style SSM vs XGBoost (PyTorch)

Short-term (4-hour-ahead) forecasting of PV plant AC power on a public dataset from two solar
plants in India. Built as an applied-research benchmark relevant to renewable-energy / Power-to-X AI work.

## Task
- **Input:** past 24 h (96 x 15-min steps) of plant AC power, irradiance, ambient and module temperature, plus time-of-day.
- **Output:** AC power for the next 4 h (16 x 15-min steps), direct multi-horizon.
- **No future weather is used** (no NWP forecasts), only past observations and the clock.
- **Target:** mean AC power per reporting inverter, scaled by each plant's training-set 99.9th percentile.

## Data
"Solar Power Generation Data" (Ani Kannal, Kaggle): 2 plants x 22 inverters, 15 May - 17 Jun 2020, 15-min resolution.
`data.py` downloads a merged copy from github.com/duffyis/SolarPowerGeneration and uses **only the raw columns**
(the pre-engineered columns are ignored; features are rebuilt here). Please cite the original Kaggle source.
Gaps up to 2 h are linearly interpolated; windows touching longer gaps are dropped.

## Protocol
- Chronological split: days 1-24 train / 25-28 validation / 29-34 test (3,972 / 738 / 1,122 windows, both plants pooled).
  A window is used only if its whole target lies in one split. Scaling stats come from the training period only.
- Early stopping and model selection on validation MAE; 3 seeds per learned model.
- Metrics on **daytime targets only (06:00-18:00)**, because night-time zeros would flatter every model.
  nRMSE / nMAE are expressed as % of plant peak power.

## Models
| Model | Notes |
|---|---|
| Persistence | repeat last observed value |
| Seasonal naive | same time yesterday |
| XGBoost | one model for all horizons (horizon as a feature), lag/rolling/weather/clock features |
| LSTM | 2 layers, 64 hidden |
| Transformer | patch embedding (4 steps/token), 2 pre-norm encoder layers, d=64 |
| Mamba (simplified) | selective state-space block with a sequential scan in plain PyTorch; d=32, state=8, no fused CUDA kernel |

## Results (test set, mean ± std over 3 seeds)
| Model | nRMSE % | nMAE % | RMSE kW | RMSE reduction vs seasonal naive |
|---|---|---|---|---|
| Persistence (last value) | 27.15 | 21.26 | 333 | -54.0% |
| Seasonal naive (same time yesterday) | 17.62 | 12.72 | 213 | 0% |
| **XGBoost** | **13.96 ± 0.09** | **10.19 ± 0.06** | 168 | +20.8% |
| LSTM | 15.06 ± 0.47 | 10.85 ± 0.27 | 181 | +14.5% |
| Transformer | 14.57 ± 0.14 | 10.76 ± 0.13 | 176 | +17.4% |
| Mamba (simplified SSM) | 15.53 ± 0.30 | 11.43 ± 0.25 | 190 | +11.9% |

Ablation (LSTM, nRMSE %, 3 seeds):

| Input window | power + weather | power only |
|---|---|---|
| 6 h | 15.22 ± 0.07 | 14.60 ± 0.15 |
| 12 h | 15.68 ± 0.89 | 14.94 ± 0.12 |
| 24 h | 15.06 ± 0.47 | 14.45 ± 0.15 |

Figures: `figures/model_comparison.png`, `figures/error_by_horizon.png`, `figures/forecast_vs_actual.png`.

## Findings and honest limitations
- XGBoost was the best model; the Transformer was second. The deep models did **not** beat the tree baseline, which is common on a small (34-day) dataset.
- Differences among LSTM / Transformer / Mamba are small relative to seed variance; treat their ranking as tentative.
- Adding past weather features did not help the LSTM here (power-only was consistently slightly better). Likely causes: small training set and noisy sensors; not investigated further.
- The test set is only 6 days from two plants in one region, with overlapping windows, so results do not show generalisation to other sites or seasons.
- The Mamba block is a simplified re-implementation and is smaller and trained for fewer epochs than the other models. It is not a faithful reproduction of the paper's model.
- Forecasts at longer horizons mostly track the typical daily curve and miss cloud-driven dips (see `forecast_vs_actual.png`); real improvement would need forecast weather inputs.

## Reproduce
```
pip install -r requirements.txt
python train.py base                 # baselines + XGBoost (3 seeds)
python train.py dl LSTM 0            # also Transformer, Mamba; seeds 0,1,2
python train.py abl 24 0 0           # ablation: window length, use_weather (0/1), seed
python report.py                     # results.md + figures/
```
(Mamba's sequential scan is slow on CPU, roughly 3 min per seed.)

## Ideas for next steps
Add numerical weather forecasts as known-future inputs; probabilistic (quantile) forecasts; longer horizons;
more sites/seasons; a Power-to-X extension (forecast-driven electrolyser scheduling).

## Figures
![Model comparison](figures/model_comparison.png)
![Forecast vs actual](figures/forecast_vs_actual.png)
![Error by horizon](figures/error_by_horizon.png)


## Interactive Dashboard
Explore the published [Tableau Public dashboard](https://public.tableau.com/app/profile/sumit.sasmal/viz/SolarPowerForecastingModelComparisonandLSTMAblation/Dashboard1) for the six-model nRMSE comparison, RMSE reduction versus the seasonal-naive baseline, and LSTM ablation across input-window lengths and weather-feature sets.

**Highlights:** XGBoost achieved the lowest nRMSE (13.96%), with a 20.8% RMSE reduction versus seasonal naive. In the tested LSTM ablations, power-only inputs slightly outperformed adding weather features.
