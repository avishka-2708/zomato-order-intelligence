
# Part B — Cancellation Prediction

## Objective
Predict whether an order will be cancelled before delivery using customer, order, restaurant and contextual features.

## Model selection
Five-fold stratified cross-validation was used to compare five classifiers. SMOTE was applied inside each training fold to address class imbalance.

| Model | OOF PR-AUC |
|---|---:|
| Logistic Regression | 0.1887 |
| HistGradientBoosting | 0.1674 |
| Random Forest | 0.1668 |
| Extra Trees | 0.1481 |
| KNN | 0.0975 |

Selected model: Logistic Regression.

## Test performance

| Metric | Result |
|---|---:|
| PR-AUC | 0.2452 |
| Precision | 0.2005 |
| Recall | 0.4904 |
| F1-score | 0.2847 |
| Threshold | 0.6618 |
| True Negatives | 1928 |
| False Positives | 307 |
| False Negatives | 80 |
| True Positives | 77 |
| Business cost | ₹14,205 |

Business cost calculation:
- False negative cost = ₹120
- False positive cost = ₹15
- Total cost = (80 × 120) + (307 × 15) = ₹14,205

## Explainability

SHAP analysis identified the following leading features:

1. Number of items
2. Delivery distance
3. COD payment
4. Promo usage
5. Price tier
6. Order value
7. Rainy weather

Full feature importance is available in `cancel_shap_importance.csv`.

## Saved artefacts

- `models/cancel_pipeline.joblib`
- `models/cancel_threshold.json`
- `reports/partB_cancel_results.json`
- `reports/cancel_shap_importance.csv`
- `experiments/cancel_cv_comparison.csv`
