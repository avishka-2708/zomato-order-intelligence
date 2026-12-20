
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from src.features import build_features

SEED = 42

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)
Path("experiments").mkdir(exist_ok=True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# Split the original training data into fit and validation sets
fit_data, val_data = train_test_split(
    train, test_size=0.2, random_state=SEED
)

y_fit = fit_data["delivery_time_min"]
y_val = val_data["delivery_time_min"]
y_train = train["delivery_time_min"]
y_test = test["delivery_time_min"]

# Frequency counts use training data only
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Determine feature columns
X_sample = build_features(fit_data, freq_counts)
numeric_cols = X_sample.select_dtypes(include=np.number).columns.tolist()
categorical_cols = X_sample.select_dtypes(exclude=np.number).columns.tolist()


def make_pipeline(estimator):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        ))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols)
    ])

    return Pipeline([
        ("features", FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )),
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])


candidates = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "RandomForest": RandomForestRegressor(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=3,
        random_state=SEED,
        n_jobs=-1
    )
}

validation_results = []
fitted_candidates = {}

for name, estimator in candidates.items():
    pipeline = make_pipeline(estimator)
    pipeline.fit(fit_data, y_fit)

    val_predictions = pipeline.predict(val_data)
    val_rmse = np.sqrt(mean_squared_error(y_val, val_predictions))

    validation_results.append({
        "model": name,
        "validation_RMSE": val_rmse
    })

    fitted_candidates[name] = pipeline

validation_df = pd.DataFrame(validation_results)
validation_df.to_csv(
    "experiments/eta_validation_comparison.csv",
    index=False
)

print("\nVALIDATION RESULTS")
print(validation_df.to_string(index=False))

# Select the model using validation RMSE only
best_name = validation_df.loc[
    validation_df["validation_RMSE"].idxmin(), "model"
]

print("\nSelected model:", best_name)

# Refit the selected model on the complete training set
final_pipeline = make_pipeline(candidates[best_name])
final_pipeline.fit(train, y_train)

# Evaluate the selected model on the test set once
test_predictions = final_pipeline.predict(test)

test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
test_mae = mean_absolute_error(y_test, test_predictions)
test_r2 = r2_score(y_test, test_predictions)

baseline_predictions = np.repeat(y_train.mean(), len(y_test))
baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

reduction = (baseline_rmse - test_rmse) / baseline_rmse * 100

joblib.dump(
    final_pipeline,
    "models/eta_pipeline.joblib",
    compress=3
)

results = {
    "selected_model": best_name,
    "validation_RMSE": float(
        validation_df.loc[
            validation_df["model"] == best_name,
            "validation_RMSE"
        ].iloc[0]
    ),
    "baseline_test_RMSE": float(baseline_rmse),
    "final_test_RMSE": float(test_rmse),
    "final_test_MAE": float(test_mae),
    "final_test_R2": float(test_r2),
    "RMSE_reduction_percent": float(reduction)
}

with open("reports/partB_eta_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nFINAL TEST RESULTS")
for key, value in results.items():
    print(f"{key}: {value}")

print(
    "\nModel size:",
    round(Path("models/eta_pipeline.joblib").stat().st_size / 1024 / 1024, 2),
    "MB"
)
print("\nSaved models/eta_pipeline.joblib")
