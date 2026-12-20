# Part C — Customer Intelligence

## 1. Customer segmentation

K-Means comparison:
|      K |      WCSS |   Dunn_Index |
|-------:|----------:|-------------:|
| 2.0000 | 3587.0425 |       0.1740 |
| 3.0000 |  900.6426 |       0.3342 |
| 4.0000 |  811.7905 |       0.0108 |
| 5.0000 |  741.7513 |       0.0138 |
| 6.0000 |  702.1487 |       0.0282 |
| 7.0000 |  667.2131 |       0.0282 |


Selected K = 3, based on the highest Dunn index. 
The WCSS values are also considered to assess the diminishing returns 
from adding more clusters.

### Segment profiles
|   segment |   customer_count |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | segment_name         | recommended_action                                      |
|----------:|-----------------:|-----------------:|----------------------:|--------------:|-------------------:|:---------------------|:--------------------------------------------------------|
|         0 |              338 |            5.076 |               647.268 |         0.150 |              0.402 | High-Value Customers | Offer premium restaurant discovery and exclusive menus. |
|         1 |              842 |            3.063 |               280.618 |         0.101 |              0.054 | High-Value Customers | Offer premium restaurant discovery and exclusive menus. |
|         2 |              620 |            9.008 |               421.314 |         0.451 |              0.097 | High-Value Customers | Offer premium restaurant discovery and exclusive menus. |

### PCA explained variance
| Component   |   Explained_Variance_Ratio |
|:------------|---------------------------:|
| PC1         |                     0.5341 |
| PC2         |                     0.4046 |
| PC3         |                     0.0337 |
| PC4         |                     0.0276 |

Components required for 95% variance: 3

### PCA cluster centroids
|   segment |     PC1 |     PC2 |
|----------:|--------:|--------:|
|    0.0000 |  1.4340 |  2.2305 |
|    1.0000 | -1.5106 |  0.0398 |
|    2.0000 |  1.2697 | -1.2700 |

PCA reduces four behavioural variables to fewer dimensions, but some information may be lost. Its components are combinations of variables and may be less interpretable than the original features.

## 2. Anomaly detection

### Method comparison
| method                |   flagged |   true_positives |   precision |   recall |     F1 |
|:----------------------|----------:|-----------------:|------------:|---------:|-------:|
| Z-score               |       120 |              120 |      1.0000 |   1.0000 | 1.0000 |
| IQR                   |       156 |              120 |      0.7692 |   1.0000 | 0.8696 |
| Isolation Forest 0.01 |       120 |              117 |      0.9750 |   0.9750 | 0.9750 |

### Isolation Forest sensitivity
| method                 |   flagged |   true_positives |   precision |   recall |     F1 |
|:-----------------------|----------:|-----------------:|------------:|---------:|-------:|
| Isolation Forest 0.005 |        60 |               60 |      1.0000 |   0.5000 | 0.6667 |
| Isolation Forest 0.01  |       120 |              117 |      0.9750 |   0.9750 | 0.9750 |
| Isolation Forest 0.02  |       240 |              120 |      0.5000 |   1.0000 | 0.6667 |

The highest-F1 method in this run is Z-score. The order-value skewness is 10.4566. A z-score rule can fail when strong skew or extreme observations distort the mean and standard deviation, masking anomalies. The observed skewness should therefore be considered when choosing a production detector.

## 3. Item-based collaborative filtering

Rating matrix sparsity: 0.9179

### RMSE comparison
| model                              |   RMSE |
|:-----------------------------------|-------:|
| Global mean                        | 1.1751 |
| Item-based collaborative filtering | 1.0055 |

The recommender uses mean-centred user ratings, positive item similarities and at most ten neighbours. High sparsity means most user-restaurant pairs are unrated, limiting available neighbours.

### Top five recommendations
|   user_id |   restaurant_id |   predicted_rating |
|----------:|----------------:|-------------------:|
|  1.000000 |       71.000000 |           2.469076 |
|  1.000000 |       58.000000 |           2.343936 |
|  1.000000 |       56.000000 |           2.288605 |
|  1.000000 |       46.000000 |           2.282392 |
|  1.000000 |        6.000000 |           2.278685 |
|  2.000000 |       42.000000 |           4.781524 |
|  2.000000 |       68.000000 |           4.723649 |
|  2.000000 |       10.000000 |           4.698831 |
|  2.000000 |        8.000000 |           4.680101 |
|  2.000000 |       59.000000 |           4.644614 |
|  3.000000 |        1.000000 |           4.000000 |
|  3.000000 |       11.000000 |           4.000000 |
|  3.000000 |       12.000000 |           4.000000 |
|  3.000000 |       13.000000 |           4.000000 |
|  3.000000 |       14.000000 |           4.000000 |