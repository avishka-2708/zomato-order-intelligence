import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.cancellation import prepare_data, build_candidates

SEED = 42
FN_COST = 120
FP_COST = 15

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)
Path("experiments").mkdir(exist_ok=True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

X_train, X_test, y_train, y_test = prepare_data(train, test)

print("Training rows:", len(X_train))
print("Cancellation rate:", round(y_train.mean(), 4))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
candidates = build_candidates(X_train)

oof_predictions = {}
cv_results = []

for name, pipeline in candidates.items():
    print(f"\nTraining {name}...")

    probabilities = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1
    )[:, 1]

    score = average_precision_score(y_train, probabilities)
    oof_predictions[name] = probabilities

    cv_results.append({
        "model": name,
        "OOF_PR_AUC": score
    })

    print("OOF PR-AUC:", round(score, 4))

cv_df = pd.DataFrame(cv_results).sort_values(
    "OOF_PR_AUC", ascending=False
)

cv_df.to_csv("experiments/cancel_cv_comparison.csv", index=False)

print("\nCROSS-VALIDATION RESULTS")
print(cv_df.to_string(index=False))

best_name = cv_df.iloc[0]["model"]
best_oof = oof_predictions[best_name]

# Select threshold using out-of-fold training predictions only
threshold_results = []

for threshold in np.unique(np.r_[0.0, best_oof, 1.0]):
    predictions = (best_oof >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_train, predictions, labels=[0, 1]
    ).ravel()

    cost = FN_COST * fn + FP_COST * fp

    threshold_results.append({
        "threshold": float(threshold),
        "cost": int(cost),
        "precision": precision_score(
            y_train, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_train, predictions, zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)
best_threshold = threshold_df.loc[
    threshold_df["cost"].idxmin(), "threshold"
]

print("\nSelected model:", best_name)
print("Selected threshold:", round(best_threshold, 4))

# Fit selected model on all training data
final_model = candidates[best_name]
final_model.fit(X_train, y_train)

# Evaluate test data once
test_probabilities = final_model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= best_threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
).ravel()

test_cost = FN_COST * fn + FP_COST * fp

metrics = {
    "selected_model": best_name,
    "selected_threshold": float(best_threshold),
    "test_PR_AUC": float(
        average_precision_score(y_test, test_probabilities)
    ),
    "test_precision": float(
        precision_score(y_test, test_predictions, zero_division=0)
    ),
    "test_recall": float(
        recall_score(y_test, test_predictions, zero_division=0)
    ),
    "test_F1": float(
        f1_score(y_test, test_predictions, zero_division=0)
    ),
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp),
    "test_business_cost_INR": int(test_cost)
}

joblib.dump(final_model, "models/cancel_pipeline.joblib", compress=3)

with open("models/cancel_threshold.json", "w") as f:
    json.dump({"threshold": float(best_threshold)}, f, indent=4)

with open("reports/partB_cancel_results.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nFINAL TEST RESULTS")
for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nSaved cancellation model and threshold.")