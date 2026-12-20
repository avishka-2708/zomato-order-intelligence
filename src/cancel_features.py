
import pandas as pd


def build_cancel_features(df):
    X = df.copy()

    X["order_ts"] = pd.to_datetime(X["order_ts"])
    X["order_hour"] = X["order_ts"].dt.hour
    X["order_day"] = X["order_ts"].dt.dayofweek
    X["is_weekend"] = (X["order_day"] >= 5).astype(int)

    drop_cols = [
        "order_id",
        "order_ts",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "prep_time_min",
        "rider_load"
    ]

    X = X.drop(columns=drop_cols, errors="ignore")

    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    X = X.merge(restaurants, on="restaurant_id", how="left")
    X = X.merge(customers, on="customer_id", how="left")

    X.drop(
        columns=["restaurant_id", "customer_id"],
        errors="ignore",
        inplace=True
    )

    return X
