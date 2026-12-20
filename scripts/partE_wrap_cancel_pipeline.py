
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import FunctionTransformer
from imblearn.pipeline import Pipeline

from src.cancel_features import build_cancel_features
from src.cancellation import prepare_data

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"

# Load the existing fitted pipeline.
old_pipeline = joblib.load(MODEL_PATH)

preprocessor = old_pipeline.named_steps["preprocessor"]
smote = old_pipeline.named_steps["smote"]
model = old_pipeline.named_steps["model"]

# Reconstruct the exact feature data used by the old pipeline.
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")

_, X_test, _, _ = prepare_data(train, test)

# Build the new raw-input pipeline.
feature_step = FunctionTransformer(
    build_cancel_features,
    validate=False
)

new_pipeline = Pipeline([
    ("features", feature_step),
    ("preprocessor", preprocessor),
    ("smote", smote),
    ("model", model)
])

# Verify that feature engineering reproduces the old input.
sample_raw = test.head(20).copy()
sample_transformed = build_cancel_features(sample_raw)

expected_columns = list(preprocessor.feature_names_in_)

assert list(sample_transformed.columns) == expected_columns, (
    "Feature columns or ordering do not match the fitted preprocessor."
)

# Compare old and new predictions before replacing the model.
old_probabilities = old_pipeline.predict_proba(X_test.head(20))[:, 1]
new_probabilities = new_pipeline.predict_proba(sample_raw)[:, 1]

max_difference = float(
    np.max(np.abs(old_probabilities - new_probabilities))
)

print("Maximum probability difference:", max_difference)

assert max_difference < 1e-12, (
    "Predictions changed. Original model has NOT been replaced."
)

# Save only after parity is established.
joblib.dump(new_pipeline, MODEL_PATH, compress=3)

print("Cancellation pipeline successfully wrapped.")
print("Pipeline steps:", list(new_pipeline.named_steps.keys()))
print("Model size (MB):", round(
    MODEL_PATH.stat().st_size / (1024 * 1024), 4
))
print("Prediction parity: PASS")
