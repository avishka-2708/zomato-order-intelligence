import numpy as np
from src.cleaning import clean_orders, flag_outliers, impute_train_test
from src.cleaning import clean_orders, flag_outliers
from sklearn.model_selection import train_test_split
import pandas as pd
from src.cleaning import clean_orders

# Load raw data while preserving the text "NA"
orders = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

print("Raw rows:", len(orders))

cleaned = clean_orders(orders)
# Required assertion checks
assert not cleaned.duplicated().any()
assert set(cleaned["city"].unique()) == {
    "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"
}
assert (cleaned["items"] >= 1).all()
assert (cleaned["distance_km"].dropna() > 0).all()
assert cleaned["order_ts"].notna().all()
assert cleaned["order_ts"].between(
    pd.Timestamp("2026-01-01 00:00"),
    pd.Timestamp("2026-04-30 23:59")
).all()
assert pd.api.types.is_numeric_dtype(cleaned["order_value_inr"])

print("Cleaned rows:", len(cleaned))
print("All cleaning assertions passed!")

# Step 5: Stratified train-test split
train, test = train_test_split(
    cleaned,
    test_size=0.2,
    random_state=42,
    stratify=cleaned["cancelled"]
)

# Save the datasets
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("Training rows:", len(train))
print("Testing rows:", len(test))

print("Training cancellation rate:", train["cancelled"].mean())
print("Testing cancellation rate:", test["cancelled"].mean())

# Step 6: Flag outliers
train, test = flag_outliers(train, test)

# Save datasets with outlier flags
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("Outlier flagging completed!")
# Step 7: Impute missing values
train_imputed, test_imputed = impute_train_test(train, test)

# Save imputed datasets separately
train_imputed.to_csv("data/train_imputed.csv", index=False)
test_imputed.to_csv("data/test_imputed.csv", index=False)

print("Imputation completed!")
# Step 8: Append outlier and imputation results to audit report

audit_cols = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather"
]

with open("reports/partA_data_audit.md", "a", encoding="utf-8") as f:

    f.write("\n## Outlier Detection and Imputation\n\n")
    f.write("| Dataset stage | Rows remaining | Missing cells |\n")
    f.write("|---|---:|---:|\n")

    f.write(
        f"| Training after outlier flagging | {len(train)} | "
        f"{int(train[audit_cols].isna().sum().sum())} |\n"
    )

    f.write(
        f"| Testing after outlier flagging | {len(test)} | "
        f"{int(test[audit_cols].isna().sum().sum())} |\n"
    )

    f.write(
        f"| Training after imputation | {len(train_imputed)} | "
        f"{int(train_imputed[audit_cols].isna().sum().sum())} |\n"
    )

    f.write(
        f"| Testing after imputation | {len(test_imputed)} | "
        f"{int(test_imputed[audit_cols].isna().sum().sum())} |\n"
    )

print("Audit report updated!")
# Step 9: Merge orders with restaurant and customer data

# Load restaurant and customer datasets
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

# Remove customer city to avoid duplicate city columns
customers = customers.drop(columns=["city"])

# First left join: orders + restaurants
merged = train_imputed.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant"
)

# Second left join: add customer information
merged = merged.merge(
    customers,
    on="customer_id",
    how="left",
    indicator="_merge_customer"
)

# Check that every order found a matching restaurant and customer
assert (merged["_merge_restaurant"] != "left_only").all()
assert (merged["_merge_customer"] != "left_only").all()

# Save merged dataset
merged.to_csv("data/train_merged.csv", index=False)

print("Merged dataset rows:", len(merged))
print("Restaurant unmatched:", (merged["_merge_restaurant"] == "left_only").sum())
print("Customer unmatched:", (merged["_merge_customer"] == "left_only").sum())
print("Data merging completed!")
# Step 10: Pandas groupby analysis

# Analysis 1: City and weather-wise performance
city_weather_analysis = merged.groupby(
    ["city", "weather"]
).agg(
    mean_delivery_time=("delivery_time_min", "mean"),
    order_count=("order_id", "count"),
    cancellation_rate=("cancelled", "mean")
).reset_index()

print("\nCity and Weather Analysis:")
print(city_weather_analysis.round(3))

# Analysis 2: Percentage of orders taking more than 60 minutes
merged["over_60_min"] = (
    merged["delivery_time_min"] > 60
)

city_delay_analysis = merged.groupby("city").agg(
    percentage_over_60=("over_60_min", "mean")
).reset_index()

city_delay_analysis["percentage_over_60"] *= 100

print("\nPercentage of Orders Taking More Than 60 Minutes:")
print(city_delay_analysis.round(2))

# Save analysis tables
city_weather_analysis.to_csv(
    "reports/city_weather_analysis.csv", index=False
)

city_delay_analysis.to_csv(
    "reports/city_delay_analysis.csv", index=False
)
# Step 11: Repeat analysis using NumPy

# Convert columns into NumPy arrays
delivery = merged["delivery_time_min"].to_numpy()
city = merged["city"].to_numpy()
weather = merged["weather"].to_numpy()

# Define category order
cities = np.array([
    "Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"
])

weathers = np.array([
    "clear", "rain", "heavy_rain"
])

# -----------------------------------
# Analysis 1: Percentage above 60 min
# -----------------------------------

# Create Boolean masks for each city
city_masks = city[:, None] == cities[None, :]

# Count orders taking more than 60 minutes
delayed_counts = (
    (delivery[:, None] > 60) & city_masks
).sum(axis=0)

# Count total orders in each city
total_counts = city_masks.sum(axis=0)

# Calculate percentages
numpy_percentages = (
    delayed_counts / total_counts
) * 100

print("\nNumPy: Percentage of orders above 60 minutes")
print(numpy_percentages)


# -----------------------------------
# Analysis 2: Mean delivery time matrix
# -----------------------------------

# Create Boolean masks for weather
weather_masks = (
    weather[:, None] == weathers[None, :]
)

# Create combined city-weather masks
pair_masks = (
    city_masks[:, :, None] &
    weather_masks[:, None, :]
)

# Calculate mean delivery time for each combination
numpy_means = (
    (pair_masks * delivery[:, None, None]).sum(axis=0)
    / pair_masks.sum(axis=0)
)

print("\nNumPy: Mean delivery time matrix")
print(numpy_means)


# -----------------------------------
# Compare NumPy with Pandas results
# -----------------------------------

pandas_percentages = (
    city_delay_analysis
    .set_index("city")
    .reindex(cities)["percentage_over_60"]
    .to_numpy()
)

pandas_means = (
    city_weather_analysis
    .pivot(
        index="city",
        columns="weather",
        values="mean_delivery_time"
    )
    .reindex(index=cities, columns=weathers)
    .to_numpy()
)

# Calculate maximum absolute differences
percentage_difference = np.max(
    np.abs(numpy_percentages - pandas_percentages)
)

mean_difference = np.max(
    np.abs(numpy_means - pandas_means)
)

print("\nMaximum percentage difference:", percentage_difference)
print("Maximum mean difference:", mean_difference)

# Verify agreement
assert np.allclose(
    numpy_percentages, pandas_percentages, atol=1e-6
)

assert np.allclose(
    numpy_means, pandas_means, atol=1e-6
)

print("Pandas and NumPy results match!")