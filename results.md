## Main results (test set, daytime 06:00-18:00 targets, mean ± std over seeds)

| Model | nRMSE % | nMAE % | RMSE kW | RMSE reduction vs seasonal naive |
|---|---|---|---|---|
| Persistence (last value) | 27.15 | 21.26 | 333 | -54.0% |
| Seasonal naive (same time yesterday) | 17.62 | 12.72 | 213 | +0.0% |
| XGBoost | 13.96 ± 0.09 | 10.19 ± 0.06 | 168 | +20.8% |
| LSTM | 15.06 ± 0.47 | 10.85 ± 0.27 | 181 | +14.5% |
| Transformer | 14.57 ± 0.14 | 10.76 ± 0.13 | 176 | +17.4% |
| Mamba (simplified SSM) | 15.53 ± 0.30 | 11.43 ± 0.25 | 190 | +11.9% |

## Ablation (LSTM): input window x weather features (nRMSE %, 3 seeds)

| Input window | power + weather | power only |
|---|---|---|
| 6 h | 15.22 ± 0.07 | 14.60 ± 0.15 |
| 12 h | 15.68 ± 0.89 | 14.94 ± 0.12 |
| 24 h | 15.06 ± 0.47 | 14.45 ± 0.15 |
