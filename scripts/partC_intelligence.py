
import json
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score, recall_score, f1_score, mean_squared_error
)
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

SEED = 42

Path("reports").mkdir(exist_ok=True)
Path("experiments").mkdir(exist_ok=True)

report = []

def add(text=""):
    report.append(str(text))


# ============================================================
# PART 1: CUSTOMER SEGMENTATION
# ============================================================

print("\n========== CUSTOMER SEGMENTATION ==========")

customers = pd.read_csv("data/customers.csv")

features = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]

X = customers[features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Pairwise distances for Dunn index
distance_matrix = cdist(X_scaled, X_scaled, metric="euclidean")

cluster_results = []
models = {}

for k in range(2, 8):
    km = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=SEED
    )

    labels = km.fit_predict(X_scaled)
    models[k] = (km, labels)

    max_diameter = 0
    min_separation = np.inf

    for i in range(k):
        idx_i = np.where(labels == i)[0]

        if len(idx_i) > 1:
            diameter = distance_matrix[np.ix_(idx_i, idx_i)].max()
            max_diameter = max(max_diameter, diameter)

        for j in range(i + 1, k):
            idx_j = np.where(labels == j)[0]
            separation = distance_matrix[np.ix_(idx_i, idx_j)].min()
            min_separation = min(min_separation, separation)

    dunn = (
        min_separation / max_diameter
        if max_diameter > 0 else 0
    )

    cluster_results.append({
        "K": k,
        "WCSS": km.inertia_,
        "Dunn_Index": dunn
    })

cluster_df = pd.DataFrame(cluster_results)

print("\nK-MEANS COMPARISON")
print(cluster_df.round(4).to_string(index=False))

cluster_df.to_csv(
    "reports/partC_kmeans_comparison.csv",
    index=False
)

# Select K with the highest Dunn index
best_k = int(
    cluster_df.loc[cluster_df["Dunn_Index"].idxmax(), "K"]
)

best_model, best_labels = models[best_k]
customers["segment"] = best_labels

print("\nSelected K:", best_k)

add("# Part C — Customer Intelligence")
add("\n## 1. Customer segmentation")
add("\nK-Means comparison:")
add(cluster_df.to_markdown(index=False, floatfmt=".4f"))
add(f"\n\nSelected K = {best_k}, based on the highest Dunn index. ")
add("The WCSS values are also considered to assess the diminishing returns ")
add("from adding more clusters.")

# Segment profiles
profiles = customers.groupby("segment").agg(
    customer_count=("customer_id", "count"),
    monthly_orders=("monthly_orders", "mean"),
    avg_order_value_inr=("avg_order_value_inr", "mean"),
    promo_share=("promo_share", "mean"),
    late_night_share=("late_night_share", "mean")
).reset_index()

# Assign descriptive names based on strongest behavioural characteristic
names = {}
for _, row in profiles.iterrows():
    vals = {
        "Frequent Customers": row["monthly_orders"],
        "High-Value Customers": row["avg_order_value_inr"],
        "Promotion Responsive": row["promo_share"],
        "Late-Night Customers": row["late_night_share"]
    }
    names[int(row["segment"])] = max(vals, key=vals.get)

profiles["segment_name"] = profiles["segment"].map(names)

def recommend_action(name):
    actions = {
        "Frequent Customers":
            "Offer loyalty rewards and subscription benefits.",
        "High-Value Customers":
            "Offer premium restaurant discovery and exclusive menus.",
        "Promotion Responsive":
            "Use targeted coupons and limited-time promotional offers.",
        "Late-Night Customers":
            "Promote late-night restaurant availability and delivery."
    }
    return actions[name]

profiles["recommended_action"] = profiles["segment_name"].apply(
    recommend_action
)

print("\nSEGMENT PROFILES")
print(profiles.round(3).to_string(index=False))

profiles.to_csv(
    "reports/partC_segment_profiles.csv",
    index=False
)

add("\n### Segment profiles")
add(profiles.to_markdown(index=False, floatfmt=".3f"))

# PCA
pca = PCA(random_state=SEED)
pca_coordinates = pca.fit_transform(X_scaled)

explained = pca.explained_variance_ratio_
components_95 = int(np.argmax(np.cumsum(explained) >= 0.95) + 1)

centroids = []

for segment in range(best_k):
    coords = pca_coordinates[best_labels == segment]
    centroids.append({
        "segment": segment,
        "PC1": coords[:, 0].mean(),
        "PC2": coords[:, 1].mean()
    })

centroid_df = pd.DataFrame(centroids)

pca_df = pd.DataFrame({
    "Component": [f"PC{i+1}" for i in range(len(explained))],
    "Explained_Variance_Ratio": explained
})

print("\nPCA EXPLAINED VARIANCE")
print(pca_df.to_string(index=False))
print("Components needed for 95% variance:", components_95)

print("\nPCA CLUSTER CENTROIDS")
print(centroid_df.round(4).to_string(index=False))

centroid_df.to_csv("reports/partC_pca_centroids.csv", index=False)

add("\n### PCA explained variance")
add(pca_df.to_markdown(index=False, floatfmt=".4f"))
add(f"\nComponents required for 95% variance: {components_95}")
add("\n### PCA cluster centroids")
add(centroid_df.to_markdown(index=False, floatfmt=".4f"))
add(
    "\nPCA reduces four behavioural variables to fewer dimensions, "
    "but some information may be lost. Its components are combinations "
    "of variables and may be less interpretable than the original features."
)


# ============================================================
# PART 2: ANOMALY DETECTION
# ============================================================

print("\n========== ANOMALY DETECTION ==========")

train_orders = pd.read_csv("data/train.csv")
test_orders = pd.read_csv("data/test.csv")

orders = pd.concat(
    [train_orders, test_orders],
    ignore_index=True
)

truth_df = pd.read_csv("data/anomaly_truth.csv")
true_ids = set(truth_df["order_id"])

orders["actual_anomaly"] = orders["order_id"].isin(
    true_ids
).astype(int)

def anomaly_metrics(name, predictions):
    y_true = orders["actual_anomaly"]
    predictions = np.asarray(predictions).astype(int)

    return {
        "method": name,
        "flagged": int(predictions.sum()),
        "true_positives": int(((predictions == 1) & (y_true == 1)).sum()),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        )
    }

value = orders["order_value_inr"]

# Z-score
z = (value - value.mean()) / value.std()
z_predictions = (z.abs() > 3).fillna(False).astype(int)

# IQR
q1 = value.quantile(0.25)
q3 = value.quantile(0.75)
iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

iqr_predictions = (
    (value < lower) | (value > upper)
).fillna(False).astype(int)

# Isolation Forest
anomaly_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

imputer = SimpleImputer(strategy="median")
X_anomaly = imputer.fit_transform(orders[anomaly_features])

iso = IsolationForest(
    contamination=0.01,
    random_state=SEED
)

iso_predictions = (iso.fit_predict(X_anomaly) == -1).astype(int)

anomaly_results = [
    anomaly_metrics("Z-score", z_predictions),
    anomaly_metrics("IQR", iqr_predictions),
    anomaly_metrics("Isolation Forest 0.01", iso_predictions)
]

anomaly_df = pd.DataFrame(anomaly_results)

print("\nANOMALY METHOD COMPARISON")
print(anomaly_df.round(4).to_string(index=False))

anomaly_df.to_csv(
    "reports/partC_anomaly_comparison.csv",
    index=False
)

add("\n## 2. Anomaly detection")
add("\n### Method comparison")
add(anomaly_df.to_markdown(index=False, floatfmt=".4f"))

# Isolation Forest sensitivity
sensitivity = []

for contamination in [0.005, 0.01, 0.02]:
    detector = IsolationForest(
        contamination=contamination,
        random_state=SEED
    )

    predictions = (
        detector.fit_predict(X_anomaly) == -1
    ).astype(int)

    sensitivity.append(
        anomaly_metrics(
            f"Isolation Forest {contamination}",
            predictions
        )
    )

sensitivity_df = pd.DataFrame(sensitivity)

print("\nISOLATION FOREST SENSITIVITY")
print(sensitivity_df.round(4).to_string(index=False))

sensitivity_df.to_csv(
    "reports/partC_anomaly_sensitivity.csv",
    index=False
)

add("\n### Isolation Forest sensitivity")
add(sensitivity_df.to_markdown(index=False, floatfmt=".4f"))

best_method = anomaly_df.sort_values(
    "F1", ascending=False
).iloc[0]["method"]

skewness = value.skew()

add(
    f"\nThe highest-F1 method in this run is {best_method}. "
    f"The order-value skewness is {skewness:.4f}. "
    "A z-score rule can fail when strong skew or extreme observations "
    "distort the mean and standard deviation, masking anomalies. "
    "The observed skewness should therefore be considered when choosing "
    "a production detector."
)


# ============================================================
# PART 3: ITEM-BASED COLLABORATIVE FILTERING
# ============================================================

print("\n========== RESTAURANT RECOMMENDER ==========")

ratings = pd.read_csv("data/interactions.csv")

n_users = ratings["user_id"].nunique()
n_items = ratings["restaurant_id"].nunique()

sparsity = 1 - len(ratings) / (3000 * 80)

print("Rating records:", len(ratings))
print("Matrix sparsity:", round(sparsity, 4))

rating_train, rating_test = train_test_split(
    ratings,
    test_size=0.20,
    random_state=SEED
)

def fit_recommender(data):
    global_mean = data["rating"].mean()

    user_means = data.groupby("user_id")["rating"].mean()

    matrix = data.pivot_table(
        index="user_id",
        columns="restaurant_id",
        values="rating"
    )

    centred = matrix.sub(user_means, axis=0).fillna(0)

    similarities = cosine_similarity(centred.T)

    similarity_df = pd.DataFrame(
        similarities,
        index=centred.columns,
        columns=centred.columns
    )

    return matrix, user_means, global_mean, similarity_df


def predict_rating(user_id, restaurant_id, fitted):
    matrix, user_means, global_mean, similarities = fitted

    if user_id not in user_means.index:
        return float(global_mean)

    user_mean = float(user_means.loc[user_id])

    if restaurant_id not in similarities.columns:
        return user_mean

    if user_id not in matrix.index:
        return user_mean

    user_ratings = matrix.loc[user_id].dropna()

    neighbours = []

    for neighbour_id, rating in user_ratings.items():
        if neighbour_id == restaurant_id:
            continue

        similarity = similarities.loc[
            restaurant_id, neighbour_id
        ]

        if similarity > 0:
            centred_rating = float(rating - user_mean)
            neighbours.append(
                (neighbour_id, similarity, centred_rating)
            )

    neighbours.sort(
        key=lambda x: (-x[1], x[0])
    )

    neighbours = neighbours[:10]

    if not neighbours:
        return user_mean

    numerator = sum(
        sim * centred_rating
        for _, sim, centred_rating in neighbours
    )

    denominator = sum(
        abs(sim)
        for _, sim, _ in neighbours
    )

    if denominator == 0:
        return user_mean

    prediction = user_mean + numerator / denominator

    return float(np.clip(prediction, 1, 5))


# Fit on training ratings only
train_fit = fit_recommender(rating_train)

global_mean = train_fit[2]

global_predictions = np.full(
    len(rating_test),
    global_mean
)

item_predictions = np.array([
    predict_rating(
        int(row.user_id),
        int(row.restaurant_id),
        train_fit
    )
    for row in rating_test.itertuples()
])

global_rmse = np.sqrt(mean_squared_error(
    rating_test["rating"],
    global_predictions
))

item_rmse = np.sqrt(mean_squared_error(
    rating_test["rating"],
    item_predictions
))

print("\nRECOMMENDER EVALUATION")
print("Global mean RMSE:", round(global_rmse, 4))
print("Item-based RMSE:", round(item_rmse, 4))

recommender_metrics = pd.DataFrame([
    {"model": "Global mean", "RMSE": global_rmse},
    {"model": "Item-based collaborative filtering", "RMSE": item_rmse}
])

recommender_metrics.to_csv(
    "reports/partC_recommender_metrics.csv",
    index=False
)

add("\n## 3. Item-based collaborative filtering")
add(f"\nRating matrix sparsity: {sparsity:.4f}")
add("\n### RMSE comparison")
add(recommender_metrics.to_markdown(index=False, floatfmt=".4f"))
add(
    "\nThe recommender uses mean-centred user ratings, positive item "
    "similarities and at most ten neighbours. High sparsity means most "
    "user-restaurant pairs are unrated, limiting available neighbours."
)

# Refit on all ratings for final recommendation lists
full_fit = fit_recommender(ratings)

recommendations = []

all_restaurants = sorted(ratings["restaurant_id"].unique())

for user_id in [1, 2, 3]:
    already_rated = set(
        ratings.loc[
            ratings["user_id"] == user_id,
            "restaurant_id"
        ]
    )

    candidates = [
        restaurant_id
        for restaurant_id in all_restaurants
        if restaurant_id not in already_rated
    ]

    for restaurant_id in candidates:
        prediction = predict_rating(
            user_id,
            restaurant_id,
            full_fit
        )

        recommendations.append({
            "user_id": user_id,
            "restaurant_id": restaurant_id,
            "predicted_rating": prediction
        })

recommendation_df = pd.DataFrame(recommendations)

recommendation_df["rounded_rating"] = (
    recommendation_df["predicted_rating"].round(6)
)

recommendation_df = recommendation_df.sort_values(
    ["user_id", "rounded_rating", "restaurant_id"],
    ascending=[True, False, True]
)

top5 = recommendation_df.groupby("user_id").head(5)

print("\nTOP 5 RECOMMENDATIONS")
print(
    top5[[
        "user_id",
        "restaurant_id",
        "predicted_rating"
    ]].round(6).to_string(index=False)
)

top5.to_csv(
    "reports/partC_top5_recommendations.csv",
    index=False
)

add("\n### Top five recommendations")
add(
    top5[[
        "user_id",
        "restaurant_id",
        "predicted_rating"
    ]].to_markdown(index=False, floatfmt=".6f")
)

# Save complete report
with open(
    "reports/partC_customer_intelligence.md",
    "w",
    encoding="utf-8"
) as f:
    f.write("\n".join(report))

print("\nPart C completed.")
print("Main report: reports/partC_customer_intelligence.md")
