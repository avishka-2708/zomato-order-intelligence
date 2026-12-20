
import joblib
import json
import pandas as pd
import shap
import matplotlib.pyplot as plt

from src.cancellation import prepare_data

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

X_train, X_test, y_train, y_test = prepare_data(train, test)

pipeline = joblib.load("models/cancel_pipeline.joblib")

preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]

X_sample = X_train.sample(
    n=min(500, len(X_train)),
    random_state=42
)

X_transformed = preprocessor.transform(X_sample)

feature_names = preprocessor.get_feature_names_out()

explainer = shap.LinearExplainer(
    model,
    X_transformed
)

shap_values = explainer(X_transformed)

importance = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": abs(shap_values.values).mean(axis=0)
}).sort_values("mean_abs_shap", ascending=False)

importance.to_csv(
    "reports/cancel_shap_importance.csv",
    index=False
)

print("\nTOP 15 IMPORTANT FEATURES")
print(importance.head(15).to_string(index=False))

print("\nSHAP analysis saved.")
