
import pandas as pd
from scipy import stats

# Load only the imputed training dataset
df = pd.read_csv("data/train_imputed.csv")

# Take random samples of 500 orders for each weather condition
clear = df[df["weather"] == "clear"]["delivery_time_min"].sample(
    n=500, random_state=42
)

rain = df[df["weather"] == "rain"]["delivery_time_min"].sample(
    n=500, random_state=42
)

# 1. Shapiro-Wilk normality tests
shapiro_clear = stats.shapiro(clear)
shapiro_rain = stats.shapiro(rain)

print("SHAPIRO-WILK NORMALITY TEST")
print("Clear weather p-value:", shapiro_clear.pvalue)
print("Rainy weather p-value:", shapiro_rain.pvalue)

# 2. Choose the appropriate comparison test
if shapiro_clear.pvalue > 0.05 and shapiro_rain.pvalue > 0.05:
    result = stats.ttest_ind(clear, rain, equal_var=False)
    test_name = "Independent Welch's t-test"
else:
    result = stats.mannwhitneyu(
        clear, rain, alternative="two-sided"
    )
    test_name = "Mann-Whitney U test"

print("\nWEATHER COMPARISON")
print("Selected test:", test_name)
print("Test statistic:", result.statistic)
print("P-value:", result.pvalue)

if result.pvalue < 0.05:
    print("Conclusion: Significant difference in delivery times.")
else:
    print("Conclusion: No statistically significant difference.")

# 3. Compare delivery times across five cities
print("\nKRUSKAL-WALLIS TEST: CITY COMPARISON")

cities = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]

city_groups = [
    df[df["city"] == city]["delivery_time_min"]
    for city in cities
]

# Display median delivery time for each city
for city, group in zip(cities, city_groups):
    print(f"{city}: Median = {group.median():.2f} minutes")

# Perform Kruskal-Wallis test
city_result = stats.kruskal(*city_groups)

print("\nKruskal-Wallis statistic:", city_result.statistic)
print("P-value:", city_result.pvalue)

if city_result.pvalue < 0.05:
    print("Conclusion: Significant difference across cities.")
else:
    print("Conclusion: No statistically significant difference across cities.")

# 4. Chi-square test: Payment mode vs Cancellation
print("\nCHI-SQUARE TEST: PAYMENT MODE VS CANCELLATION")

observed = pd.crosstab(df["payment_mode"], df["cancelled"])

chi2, p_value, dof, expected = stats.chi2_contingency(observed)

expected_table = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

print("\nObserved frequencies:")
print(observed)

print("\nExpected frequencies:")
print(expected_table.round(2))

print("\nChi-square statistic:", chi2)
print("Degrees of freedom:", dof)
print("P-value:", p_value)

if p_value < 0.05:
    print("Conclusion: Payment mode and cancellation are significantly associated.")
else:
    print("Conclusion: No significant association between payment mode and cancellation.")


# 5. 95% Confidence Interval for Mean Delivery Time
print("\n95% CONFIDENCE INTERVAL")

delivery = df["delivery_time_min"]

n = len(delivery)
mean = delivery.mean()
std = delivery.std(ddof=1)

margin = 1.96 * std / (n ** 0.5)

lower = mean - margin
upper = mean + margin

print("Sample size:", n)
print("Mean delivery time:", mean)
print("95% Confidence Interval:", (lower, upper))


# Type I and Type II errors
print("\nTYPE I AND TYPE II ERRORS")

print("Type I Error: Concluding that clear and rainy weather")
print("have different delivery-time distributions when they actually do not.")

print("Type II Error: Concluding that there is no significant")
print("difference when a true difference actually exists.")

# 6. Save hypothesis testing results to Markdown report

with open("reports/partA_hypothesis_tests.md", "w", encoding="utf-8") as f:

    f.write("# Part A: Statistical Hypothesis Testing\n\n")

    f.write("## 1. Shapiro-Wilk Normality Test\n\n")
    f.write(f"- Clear weather p-value: {shapiro_clear.pvalue:.6e}\n")
    f.write(f"- Rainy weather p-value: {shapiro_rain.pvalue:.6e}\n")
    f.write("- Both groups fail the normality test at alpha = 0.05.\n\n")

    f.write("## 2. Weather Comparison\n\n")
    f.write(f"- Selected test: {test_name}\n")
    f.write(f"- Test statistic: {result.statistic:.4f}\n")
    f.write(f"- P-value: {result.pvalue:.6e}\n")
    f.write("- Conclusion: Significant difference in delivery-time distributions between clear and rainy weather.\n\n")

    f.write("## 3. City Comparison\n\n")
    f.write("- Test: Kruskal-Wallis\n")
    f.write(f"- Statistic: {city_result.statistic:.4f}\n")
    f.write(f"- P-value: {city_result.pvalue:.6f}\n")
    f.write("- Conclusion: No statistically significant difference across cities.\n\n")

    f.write("## 4. Payment Mode and Cancellation\n\n")
    f.write("### Observed frequencies\n\n")
    f.write(observed.to_markdown())
    f.write("\n\n### Expected frequencies\n\n")
    f.write(expected_table.to_markdown())
    f.write("\n\n")
    f.write(f"- Chi-square statistic: {chi2:.4f}\n")
    f.write(f"- Degrees of freedom: {dof}\n")
    f.write(f"- P-value: {p_value:.6e}\n")
    f.write("- Conclusion: Payment mode and cancellation are significantly associated.\n\n")

    f.write("## 5. 95% Confidence Interval\n\n")
    f.write(f"- Sample size: {n}\n")
    f.write(f"- Mean delivery time: {mean:.4f} minutes\n")
    f.write(f"- Lower limit: {lower:.4f} minutes\n")
    f.write(f"- Upper limit: {upper:.4f} minutes\n\n")

    f.write("## 6. Type I and Type II Errors\n\n")
    f.write("- Type I Error: Concluding that clear and rainy weather have different delivery-time distributions when they actually do not.\n")
    f.write("- Type II Error: Failing to detect a real difference between clear and rainy weather delivery-time distributions.\n")

print("\nHypothesis testing report saved successfully!")
