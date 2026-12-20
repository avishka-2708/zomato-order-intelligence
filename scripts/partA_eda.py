
import numpy as np
import pandas as pd

# Load the imputed training data only
train = pd.read_csv("data/train_imputed.csv")

# --------------------------------
# 1. Skewness before and after log
# --------------------------------

columns = ["delivery_time_min", "order_value_inr"]

skewness_results = []

for column in columns:
    original_skew = train[column].skew()
    log_skew = np.log1p(train[column]).skew()

    skewness_results.append({
        "Feature": column,
        "Skewness before log": original_skew,
        "Skewness after log": log_skew
    })

skewness_table = pd.DataFrame(skewness_results)

print("\nSkewness Analysis:")
print(skewness_table.round(4))


# --------------------------------
# 2. Top 3 correlations with delivery time
# --------------------------------

numeric_data = train.select_dtypes(include=np.number)

correlations = numeric_data.corr()["delivery_time_min"]

# Remove correlation of delivery_time_min with itself
correlations = correlations.drop("delivery_time_min")

# Select the three strongest correlations by absolute value
top_correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
).head(3)

print("\nTop 3 Features Correlated with Delivery Time:")
print(top_correlations.round(4))


# --------------------------------
# 3. Data Quality Assessment
# --------------------------------

# Load raw data so we can identify the original defects
raw = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

# ACCURACY: impossible item counts or negative distances
items = pd.to_numeric(raw["items"], errors="coerce")
distance = pd.to_numeric(raw["distance_km"], errors="coerce")

accuracy_mask = (items == 0) | (distance < 0)
accuracy_count = accuracy_mask.sum()


# COMPLETENESS: missing cells and text "NA"
missing_columns = [
    "distance_km", "prep_time_min",
    "rider_load", "weather"
]

completeness_mask = (
    raw[missing_columns].isna().any(axis=1)
    | (raw["weather"].astype(str).str.strip() == "NA")
)

completeness_count = completeness_mask.sum()
missing_cell_count = raw[missing_columns].isna().sum().sum()
text_na_count = (
    raw["weather"].astype(str).str.strip() == "NA"
).sum()


# CONSISTENCY: mixed date formats, city formats and text order values

# Count rows using the day-first date format
alternate_date_mask = raw["order_ts"].astype(str).str.contains(
    "/", regex=False
)

# Check city standardisation
normalised_city = (
    raw["city"].astype(str)
    .str.strip()
    .str.title()
    .replace({"Bangalore": "Bengaluru"})
)

city_mask = normalised_city != raw["city"].astype(str)

# Check order values stored as non-numeric text
cleaned_values = (
    raw["order_value_inr"].astype(str)
    .str.replace("INR", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)

order_value_mask = pd.to_numeric(
    cleaned_values, errors="coerce"
).isna()

consistency_mask = (
    alternate_date_mask | city_mask | order_value_mask
)

consistency_count = consistency_mask.sum()


# TIMELINESS: timestamps outside the allowed date window
timestamps = raw["order_ts"].astype(str)
parsed_dates = pd.Series(
    pd.NaT, index=raw.index, dtype="datetime64[ns]"
)

year_first = timestamps.str.match(r"^\d{4}-\d{2}-\d{2}")
day_first = timestamps.str.match(r"^\d{2}/\d{2}/\d{4}")

parsed_dates.loc[year_first] = pd.to_datetime(
    timestamps.loc[year_first],
    format="%Y-%m-%d %H:%M",
    errors="coerce"
)

parsed_dates.loc[day_first] = pd.to_datetime(
    timestamps.loc[day_first],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

start_date = pd.Timestamp("2026-01-01 00:00")
end_date = pd.Timestamp("2026-04-30 23:59")

timeliness_mask = (
    parsed_dates.isna()
    | (parsed_dates < start_date)
    | (parsed_dates > end_date)
)

timeliness_count = timeliness_mask.sum()


# Create the final table
quality_table = pd.DataFrame({
    "Dimension": [
        "Accuracy",
        "Completeness",
        "Consistency",
        "Timeliness"
    ],
    "Defect found": [
        "Zero items or negative delivery distance",
        "Missing values and text NA",
        "Mixed date formats, non-standard cities and text order values",
        "Timestamps outside the permitted date window"
    ],
    "Affected rows": [
        accuracy_count,
        completeness_count,
        consistency_count,
        timeliness_count
    ],
    "Cleaning step": [
        "Step 4: Remove impossible values",
        "Step 2: Convert NA; retain genuine missing values",
        "Steps 2 and 3: Standardise strings and correct types",
        "Step 3: Parse and validate timestamps"
    ]
})

print("\nData Quality Assessment:")
print(quality_table.to_string(index=False))

print("\nAdditional completeness details:")
print("Missing cells:", missing_cell_count)
print("Text NA values:", text_na_count)

# Save EDA results
with open("reports/partA_eda.md", "w", encoding="utf-8") as f:
    f.write("# Part A: Exploratory Data Analysis\n\n")

    f.write("## Skewness Analysis\n\n")
    f.write(skewness_table.to_markdown(index=False))
    f.write("\n\n## Top Three Correlations\n\n")
    f.write(top_correlations.rename("Correlation").to_frame().to_markdown())
    f.write("\n\n## Data Quality Assessment\n\n")
    f.write(quality_table.to_markdown(index=False))
    f.write("\n")
