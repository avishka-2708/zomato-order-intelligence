
import numpy as np
import pandas as pd


def build_features(df, freq_counts):
    X = df.copy()

    X["order_ts"] = pd.to_datetime(X["order_ts"])
    X["hour"] = X["order_ts"].dt.hour
    X["is_peak_hour"] = X["hour"].between(19, 21).astype(int)

    X["hour_sin"] = np.sin(2 * np.pi * X["hour"] / 24)
    X["hour_cos"] = np.cos(2 * np.pi * X["hour"] / 24)

    restaurants = pd.read_csv("data/restaurants.csv")
    X = X.merge(restaurants, on="restaurant_id", how="left")

    X["restaurant_frequency"] = (
        X["restaurant_id"].map(freq_counts).fillna(0)
    )

    X["distance_rain_interaction"] = (
        X["distance_km"]
        * X["weather"].isin(["rain", "heavy_rain"]).astype(int)
    )

    X["distance_band"] = pd.cut(
        X["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"]
    ).astype(object)

    # Remove identifiers and information unavailable at order placement
    X = X.drop(
        columns=[
            "order_id",
            "customer_id",
            "restaurant_id",
            "delivery_time_min",
            "cancelled",
            "refund_issued",
            "prep_time_min",
            "rider_load",
            "order_ts",
        ],
        errors="ignore"
    )

    return X
