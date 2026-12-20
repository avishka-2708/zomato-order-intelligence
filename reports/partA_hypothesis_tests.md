# Part A: Statistical Hypothesis Testing

## 1. Shapiro-Wilk Normality Test

- Clear weather p-value: 2.174667e-09
- Rainy weather p-value: 9.231738e-06
- Both groups fail the normality test at alpha = 0.05.

## 2. Weather Comparison

- Selected test: Mann-Whitney U test
- Test statistic: 89128.5000
- P-value: 3.995956e-15
- Conclusion: Significant difference in delivery-time distributions between clear and rainy weather.

## 3. City Comparison

- Test: Kruskal-Wallis
- Statistic: 2.9936
- P-value: 0.558898
- Conclusion: No statistically significant difference across cities.

## 4. Payment Mode and Cancellation

### Observed frequencies

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

### Expected frequencies

| payment_mode   |        0 |        1 |
|:---------------|---------:|---------:|
| card           | 1810.27  | 126.731  |
| cod            | 1701.86  | 119.142  |
| upi            | 4577.54  | 320.459  |
| wallet         |  852.331 |  59.6689 |

- Chi-square statistic: 182.2249
- Degrees of freedom: 3
- P-value: 2.917233e-39
- Conclusion: Payment mode and cancellation are significantly associated.

## 5. 95% Confidence Interval

- Sample size: 9568
- Mean delivery time: 53.9166 minutes
- Lower limit: 53.6249 minutes
- Upper limit: 54.2083 minutes

## 6. Type I and Type II Errors

- Type I Error: Concluding that clear and rainy weather have different delivery-time distributions when they actually do not.
- Type II Error: Failing to detect a real difference between clear and rainy weather delivery-time distributions.
