
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

SEED = 42


def prepare_data(train, test):
    train = train.copy()
    test = test.copy()

    for df in (train, test):
        df["order_ts"] = pd.to_datetime(df["order_ts"])
        df["order_hour"] = df["order_ts"].dt.hour
        df["order_day"] = df["order_ts"].dt.dayofweek
        df["is_weekend"] = (df["order_day"] >= 5).astype(int)

    y_train = train["cancelled"].astype(int)
    y_test = test["cancelled"].astype(int)

    # Keep customer_id and restaurant_id until after their respective merges.
    drop_cols = [
        "order_id",
        "order_ts",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "prep_time_min",
        "rider_load"
    ]

    X_train = train.drop(columns=drop_cols, errors="ignore")
    X_test = test.drop(columns=drop_cols, errors="ignore")

    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    X_train = X_train.merge(
        restaurants, on="restaurant_id", how="left"
    )
    X_test = X_test.merge(
        restaurants, on="restaurant_id", how="left"
    )

    X_train = X_train.merge(
        customers, on="customer_id", how="left"
    )
    X_test = X_test.merge(
        customers, on="customer_id", how="left"
    )

    X_train.drop(
        columns=["restaurant_id", "customer_id"],
        errors="ignore",
        inplace=True
    )
    X_test.drop(
        columns=["restaurant_id", "customer_id"],
        errors="ignore",
        inplace=True
    )

    return X_train, X_test, y_train, y_test


def build_candidates(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()

    preprocessor = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ))
            ]),
            categorical
        )
    ])

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=SEED
        ),
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            min_samples_leaf=3,
            random_state=SEED,
            n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=200,
            class_weight="balanced",
            min_samples_leaf=3,
            random_state=SEED,
            n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            random_state=SEED
        )
    }

    candidates = {}

    for name, model in models.items():
        candidates[name] = ImbPipeline([
            ("preprocessor", clone(preprocessor)),
            ("smote", SMOTE(random_state=SEED)),
            ("model", model)
        ])

    return candidates
