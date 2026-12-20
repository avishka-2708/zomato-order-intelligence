
import pandas as pd


def _start_audit(df):
    """Create a fresh audit report and record raw data statistics."""
    columns = ["distance_km", "prep_time_min", "rider_load", "weather"]
    missing = int(df[columns].isna().sum().sum())

    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
        f.write(
            "# Part A: Data Cleaning and Audit\n\n"
            "| Cleaning step | Rows remaining | Missing cells |\n"
            "|---|---:|---:|\n"
            f"| Raw data | {len(df)} | {missing} |\n"
        )


def _log_step(df, step_name):
    """Append row count and missing-cell statistics to the audit."""
    columns = ["distance_km", "prep_time_min", "rider_load", "weather"]
    missing = int(df[columns].isna().sum().sum())

    with open("reports/partA_data_audit.md", "a", encoding="utf-8") as f:
        f.write(f"| {step_name} | {len(df)} | {missing} |\n")


def clean_orders(df):
    """Apply the four required cleaning steps in order."""
    df = df.copy()

    # Start a fresh audit report
    _start_audit(df)

    # Step 1: Remove exact duplicate rows
    df = df.drop_duplicates().copy()
    _log_step(df, "Step 1: Remove exact duplicates")

    # Step 2: Standardise strings
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace("NA", pd.NA)

    _log_step(df, "Step 2: Standardise strings")

    # Step 3: Correct data types
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    # Parse the two date formats separately
    year_first = df["order_ts"].str.match(r"^\d{4}-")

    parsed_dates = pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns]"
    )

    parsed_dates.loc[year_first] = pd.to_datetime(
        df.loc[year_first, "order_ts"],
        format="%Y-%m-%d %H:%M"
    )

    parsed_dates.loc[~year_first] = pd.to_datetime(
        df.loc[~year_first, "order_ts"],
        format="%d/%m/%Y %H:%M"
    )

    df["order_ts"] = parsed_dates

    _log_step(df, "Step 3: Correct data types")

    # Step 4: Remove impossible values
    df["items"] = pd.to_numeric(df["items"])
    df["distance_km"] = pd.to_numeric(df["distance_km"])

    df = df[
        (df["items"] != 0)
        & (df["distance_km"].isna() | (df["distance_km"] >= 0))
    ].copy()

    _log_step(df, "Step 4: Remove impossible values")

    return df
def flag_outliers(train, test):
    """Flag order-value outliers using training-set IQR boundaries."""

    train = train.copy()
    test = test.copy()

    # Calculate quartiles using training data only
    Q1 = train["order_value_inr"].quantile(0.25)
    Q3 = train["order_value_inr"].quantile(0.75)

    # Calculate interquartile range
    IQR = Q3 - Q1

    # Calculate outlier boundaries
    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    # Flag outliers in both datasets
    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower_limit) |
        (train["order_value_inr"] > upper_limit)
    ).astype(int)

    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower_limit) |
        (test["order_value_inr"] > upper_limit)
    ).astype(int)

    print("Lower outlier limit:", lower_limit)
    print("Upper outlier limit:", upper_limit)
    print("Training outliers:", train["is_value_outlier"].sum())
    print("Testing outliers:", test["is_value_outlier"].sum())

    return train, test
def impute_train_test(train, test):
    """Fill missing values using statistics learned from training data."""

    train = train.copy()
    test = test.copy()

    # Identify numeric columns
    numeric_cols = train.select_dtypes(include="number").columns

    # Calculate medians using training data only
    medians = train[numeric_cols].median()

    # Apply training medians to both datasets
    train[numeric_cols] = train[numeric_cols].fillna(medians)
    test[numeric_cols] = test[numeric_cols].fillna(medians)

    # Calculate weather mode using training data only
    weather_mode = train["weather"].mode()[0]

    # Fill missing weather values
    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

    # Confirm that no missing values remain
    assert train.isna().sum().sum() == 0
    assert test.isna().sum().sum() == 0

    print("Weather mode:", weather_mode)
    print("Missing values in training:", train.isna().sum().sum())
    print("Missing values in testing:", test.isna().sum().sum())

    return train, test