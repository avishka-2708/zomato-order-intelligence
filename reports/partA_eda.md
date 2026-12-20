# Part A: Exploratory Data Analysis

## Skewness Analysis

| Feature           |   Skewness before log |   Skewness after log |
|:------------------|----------------------:|---------------------:|
| delivery_time_min |               0.71726 |           -0.0730065 |
| order_value_inr   |              10.5778  |            0.674052  |

## Top Three Correlations

|               |   Correlation |
|:--------------|--------------:|
| distance_km   |      0.782005 |
| prep_time_min |      0.370282 |
| rider_load    |      0.19145  |

## Data Quality Assessment

| Dimension    | Defect found                                                  |   Affected rows | Cleaning step                                        |
|:-------------|:--------------------------------------------------------------|----------------:|:-----------------------------------------------------|
| Accuracy     | Zero items or negative delivery distance                      |              40 | Step 4: Remove impossible values                     |
| Completeness | Missing values and text NA                                    |            1432 | Step 2: Convert NA; retain genuine missing values    |
| Consistency  | Mixed date formats, non-standard cities and text order values |            3685 | Steps 2 and 3: Standardise strings and correct types |
| Timeliness   | Timestamps outside the permitted date window                  |               0 | Step 3: Parse and validate timestamps                |
