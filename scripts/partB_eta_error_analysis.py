import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error

test = pd.read_csv("data/test.csv")
model = joblib.load("models/eta_pipeline.joblib")

predictions = model.predict(test)

results = test[["city", "distance_km", "delivery_time_min"]].copy()
results["predicted_delivery_time"] = predictions
results["absolute_error"] = np.abs(
    results["delivery_time_min"] - results["predicted_delivery_time"]
)
results["error"] = (
    results["predicted_delivery_time"] - results["delivery_time_min"]
)

results["distance_band"] = pd.cut(
    results["distance_km"],
    bins=[-np.inf, 3, 7, np.inf],
    labels=["short", "medium", "long"]
)

def summarise(group):
    return pd.Series({
        "orders": len(group),
        "MAE": mean_absolute_error(
            group["delivery_time_min"],
            group["predicted_delivery_time"]
        ),
        "RMSE": np.sqrt(mean_squared_error(
            group["delivery_time_min"],
            group["predicted_delivery_time"]
        )),
        "mean_error": group["error"].mean()
    })

city_analysis = (
    results.groupby("city", observed=True)
    .apply(summarise)
    .reset_index()
)
city_analysis["segment"] = "city"

distance_analysis = (
    results.groupby("distance_band", observed=True)
    .apply(summarise)
    .reset_index()
    .rename(columns={"distance_band": "city"})
)
distance_analysis["segment"] = "distance"

combined = pd.concat(
    [city_analysis, distance_analysis],
    ignore_index=True
)

combined.to_csv(
    "reports/eta_error_analysis.csv",
    index=False
)

print(combined.to_string(index=False))
print("\nSaved reports/eta_error_analysis.csv")