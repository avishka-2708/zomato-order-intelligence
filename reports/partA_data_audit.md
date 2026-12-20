# Part A: Data Cleaning and Audit

| Cleaning step | Rows remaining | Missing cells |
|---|---:|---:|
| Raw data | 12400 | 1245 |
| Step 1: Remove exact duplicates | 12000 | 1200 |
| Step 2: Standardise strings | 12000 | 1440 |
| Step 3: Correct data types | 12000 | 1440 |
| Step 4: Remove impossible values | 11960 | 1437 |

## Outlier Detection and Imputation

| Dataset stage | Rows remaining | Missing cells |
|---|---:|---:|
| Training after outlier flagging | 9568 | 1148 |
| Testing after outlier flagging | 2392 | 289 |
| Training after imputation | 9568 | 0 |
| Testing after imputation | 2392 | 0 |
