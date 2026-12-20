
import inspect
import joblib

from src.features import build_features
from src.cancellation import prepare_data

print("\n========== SHARED FEATURE FUNCTION ==========")
print(inspect.getsource(build_features))

print("\n========== CANCELLATION TRAINING PREPARATION ==========")
print(inspect.getsource(prepare_data))

pipeline = joblib.load("models/cancel_pipeline.joblib")
preprocessor = pipeline.named_steps["preprocessor"]

print("\n========== CANCELLATION PREPROCESSOR ==========")

if hasattr(preprocessor, "feature_names_in_"):
    print("Expected input columns:")
    for column in preprocessor.feature_names_in_:
        print("-", column)

print("Expected feature count:", preprocessor.n_features_in_)

print("\n========== ETA FEATURE FUNCTION ARGUMENTS ==========")
eta = joblib.load("models/eta_pipeline.joblib")
print(eta.named_steps["features"].kw_args)

print("\n========== DIAGNOSTIC COMPLETE ==========")
