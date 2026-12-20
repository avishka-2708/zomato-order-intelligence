# Part B — Delivery Time Prediction

## Model Selection
Three regression models were evaluated using a validation split:
- Linear Regression
- Ridge Regression
- Random Forest

Ridge Regression achieved the lowest validation RMSE and was selected.

## Final Test Results

| Metric | Result |
|---|---:|
| Baseline RMSE | 14.75 min |
| Final RMSE | 6.12 min |
| MAE | 4.66 min |
| R² | 0.8281 |
| RMSE Reduction | 58.54% |

The model exceeds the required 30% RMSE reduction over the baseline.

## Error Analysis

### City-wise Performance

| City | Orders | MAE | RMSE |
|---|---:|---:|---:|
| Bengaluru | 518 | 4.64 | 5.87 |
| Delhi | 450 | 4.56 | 5.98 |
| Hyderabad | 426 | 4.27 | 5.89 |
| Mumbai | 525 | 4.71 | 6.11 |
| Pune | 473 | 5.07 | 6.69 |

### Distance-wise Performance

| Distance | Orders | MAE | RMSE |
|---|---:|---:|---:|
| Short | 950 | 4.11 | 5.08 |
| Medium | 1021 | 4.41 | 5.51 |
| Long | 330 | 5.41 | 6.84 |

Long-distance deliveries have the highest prediction error.

## Leakage Prevention
The model excludes actual preparation time, actual rider load, delivery time, cancellation status and refund information. Restaurant historical average preparation time is retained as an available feature.

## Saved Model
`models/eta_pipeline.joblib`