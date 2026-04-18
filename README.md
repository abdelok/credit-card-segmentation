# 💳 Credit Card Customer Segmentation

> Unsupervised Machine Learning project segmenting 8,950 credit card customers into distinct behavioral profiles using KMeans Clustering — enabling data-driven marketing, risk detection, and personalized financial products.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-KMeans-orange)
![Pandas](https://img.shields.io/badge/Pandas-2.0-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![ML](https://img.shields.io/badge/Type-Unsupervised%20ML-purple)

---

## Business Context

A financial institution holds behavioral data on **8,950 active credit card holders** — but treats them all the same. Generic marketing campaigns waste budget. Risky customers go undetected. High-value customers churn without targeted retention.

**The solution:** apply unsupervised Machine Learning to let the data reveal its own natural customer groupings — no labels, no assumptions.

---

## Objectives

- Segment customers by **spending behavior** (balance, one-off purchases, installments)
- Identify distinct **payment habit profiles** (minimum payers vs full payers)
- Classify customers by **card usage patterns** (cash advance dependency vs purchase frequency)
- Provide **actionable business recommendations** per segment

---

## Dataset

| Property | Value |
|----------|-------|
| Source | ProAI Datasets |
| Rows | 8,950 customers |
| Features | 18 behavioral variables |
| Target | None (unsupervised) |

**Key features:** `BALANCE`, `PURCHASES`, `CASH_ADVANCE`, `CREDIT_LIMIT`, `MINIMUM_PAYMENTS`, `PRC_FULL_PAYMENT`, `PURCHASES_FREQUENCY`, `ONEOFF_PURCHASES`, `INSTALLMENTS_PURCHASES`

---

## Methodology

### Step 1 — Exploratory Data Analysis
- Distribution analysis with histograms + KDE curves to understand feature spread
- Outlier detection with boxplots — identified heavy right-skew in CASH_ADVANCE and PURCHASES
- Full correlation heatmap across all 18 variables

### Step 2 — Data Preprocessing
- **Missing value imputation:** mean strategy applied to `MINIMUM_PAYMENTS` (313 nulls) and `CREDIT_LIMIT` (1 null)
- **Z-score standardization:** all features scaled to mean=0, std=1 to prevent distance-based bias in KMeans

### Step 3 — Optimal K Selection
Two complementary validation methods used per analysis:

| Method | Logic |
|--------|-------|
| **Elbow Method** | Minimize within-cluster sum of squared distances (inertia) |
| **Silhouette Score** | Maximize inter-cluster separation and intra-cluster cohesion |

Using both methods together ensures statistically sound cluster selection — not just a visual guess.

### Step 4 — Three Independent Clustering Analyses

| Analysis | Features | Optimal K | Business Question |
|----------|----------|-----------|-------------------|
| Spending Behavior | BALANCE, ONEOFF_PURCHASES, INSTALLMENTS_PURCHASES | 5 | How do customers spend? |
| Payment Habits | MINIMUM_PAYMENTS, PRC_FULL_PAYMENT | 7 | How do customers pay? |
| Card Usage | CASH_ADVANCE, PURCHASES_FREQUENCY | 5 | How often do customers use their card? |

---

## Results

### Spending Behavior Segments (K=5)

| Cluster | Profile | Characteristics |
|---------|---------|-----------------|
| 0 | Low Activity | Low balance, minimal purchases |
| 1 | Installment Buyers | High installment purchases, moderate balance |
| 2 | High Spenders | Large one-off purchases, high balance |
| 3 | Cash Users | High balance, low purchases |
| 4 | Balanced Users | Mix of purchases and balance management |

### Payment Habit Segments (K=7)
- **Full Payers** — pay 100% of balance monthly (lowest risk)
- **Minimum Payers** — pay only the minimum (highest revenue from interest)
- **Irregular Payers** — inconsistent behavior (monitoring required)

### Card Usage Segments (K=5)
- **Frequent Buyers** — high purchase frequency, minimal cash advance
- **Cash Advance Dependent** — rely almost exclusively on cash withdrawals
- **Inactive** — rarely use the card for anything

---

## Visualizations

### Feature Distributions
![Distributions](outputs/distributions.png)

### Outlier Detection — Boxplots
![Boxplots](outputs/boxplots.png)

### Correlation Heatmap
![Correlation](outputs/correlation_heatmap.png)

### Elbow Method — Finding Optimal K
![Elbow](outputs/elbow_method.png)

### Silhouette Score Validation
![Silhouette](outputs/silhouette_scores.png)

### 3D Cluster Visualization — Spending Behavior
![3D Clusters](outputs/clusters_3d.png)

### Cluster Profiles — Mean Feature Values per Segment
![Cluster profiles](outputs/cluster_profiles.png)

---

## Business Recommendations

| Segment | Action | Expected Impact |
|---------|--------|-----------------|
| Full Payers | Offer premium cards + credit limit increase | Increase lifetime value |
| Minimum Payers | Debt restructuring plans | Reduce default risk |
| High Spenders | Cashback rewards + loyalty programs | Reduce churn |
| Cash Advance Users | Flag for risk monitoring | Early default detection |
| Inactive | Re-engagement campaigns + bonus offers | Reactivate dormant revenue |

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| Pandas | Data manipulation & cleaning |
| NumPy | Numerical operations |
| Scikit-Learn | KMeans, Silhouette Score |
| Matplotlib | Static & 3D visualizations |
| Seaborn | Statistical plots |

---

## Project Structure

```
credit-card-segmentation/
├── notebooks/
│   └── 8_Progetto_Machine_Learning.ipynb
├── outputs/
│   ├── distributions.png
│   ├── boxplots.png
│   ├── correlation_heatmap.png
│   ├── elbow_method.png
│   ├── silhouette_scores.png
│   ├── clusters_3d.png
│   └── cluster_profiles.png
└── README.md
```

---

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

Open `notebooks/8_Progetto_Machine_Learning.ipynb` and run all cells.

---

## Key Takeaways

- KMeans with **dual validation** (Elbow + Silhouette) produces statistically reliable segments
- **Z-score standardization** is critical before distance-based clustering
- Running **3 independent analyses** on different feature groups reveals richer behavioral nuance than a single all-features model
- Customer segmentation directly translates to **revenue impact** — not just academic insight

---

## About

This project demonstrates applied Machine Learning skills on a real-world financial dataset: from EDA and preprocessing to unsupervised modeling, cluster validation, and business storytelling.

**Open to freelance data science and ML projects** — feel free to reach out!
