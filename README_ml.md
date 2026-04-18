# 💳 Credit Card Customer Segmentation — KMeans Clustering

> An end-to-end Machine Learning project applying KMeans clustering to segment credit card customers into behavioral profiles — enabling targeted marketing and personalized financial products.

![Python](https://img.shields.io/badge/Python-3.x-blue) ![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange) ![Pandas](https://img.shields.io/badge/Pandas-2.0-green) ![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## The Business Problem

A financial institution has data on **8,950 credit card customers** across 18 behavioral variables — but no clear picture of who their customers really are.

Without customer segmentation, marketing campaigns are generic, offers are irrelevant, and churn goes undetected.

This project applies **unsupervised Machine Learning (KMeans Clustering)** to answer:
1. How can customers be grouped by **spending behavior**?
2. What are the distinct **payment habit profiles**?
3. Which customers rely on **cash advances vs purchases**?

---

## Methodology

### 1. Exploratory Data Analysis
- Distribution analysis with histograms + KDE
- Outlier detection with boxplots
- Correlation heatmap across all 18 variables

### 2. Data Preprocessing
- Missing value imputation (mean strategy for `MINIMUM_PAYMENTS` and `CREDIT_LIMIT`)
- Feature standardization (Z-score normalization)

### 3. Optimal K Selection
Two complementary methods used:
- **Elbow Method** — minimize within-cluster sum of squared distances
- **Silhouette Score** — maximize inter-cluster separation

### 4. Three Independent Clustering Analyses

| Analysis | Features Used | Optimal K |
|----------|--------------|-----------|
| Spending Behavior | BALANCE, ONEOFF_PURCHASES, INSTALLMENTS_PURCHASES | 5 |
| Payment Habits | MINIMUM_PAYMENTS, PRC_FULL_PAYMENT | 7 |
| Card Usage Frequency | CASH_ADVANCE, PURCHASES_FREQUENCY | 5 |

---

## Key Customer Segments Found

### Spending Behavior Clusters
- **High Spenders** — large one-off purchases, high balance
- **Installment Buyers** — prefer spreading payments over time
- **Low Activity** — minimal purchases, low balance
- **Cash Users** — rely heavily on cash advances
- **Balanced Users** — mix of purchases and balance management

### Payment Habit Clusters
- **Full Payers** — consistently pay full balance (low risk)
- **Minimum Payers** — pay only minimum (high risk, high revenue)
- **Irregular Payers** — inconsistent payment behavior

### Card Usage Clusters
- **Frequent Buyers** — high purchase frequency, low cash advance
- **Cash Advance Users** — rely on cash, rarely purchase
- **Inactive** — low usage across all metrics

---

## Visualizations

### Feature Distributions
![Distributions](outputs/distributions.png)

### Outlier Detection — Boxplots
![Boxplots](outputs/boxplots.png)

### Correlation Heatmap
![Correlation](outputs/correlation_heatmap.png)

### Elbow Method — Optimal K Selection
![Elbow](outputs/elbow_method.png)

### Silhouette Scores
![Silhouette](outputs/silhouette_scores.png)

### 3D Cluster Visualization — Spending Behavior
![3D Clusters](outputs/clusters_3d.png)

### Cluster Profiles — Feature Means
![Cluster profiles](outputs/cluster_profiles.png)

---

## Business Recommendations

1. **Target Full Payers** with premium products — low default risk, high lifetime value
2. **Intervene with Minimum Payers** — offer restructuring plans before default
3. **Cash Advance Users** — high revenue segment, but flag for risk monitoring
4. **Inactive Customers** — re-engagement campaigns with personalized offers
5. **High Spenders** — ideal candidates for credit limit increases and rewards programs

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-Learn | KMeans, Silhouette Score |
| Matplotlib | Static visualizations |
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

## About

This project demonstrates unsupervised Machine Learning skills applied to a real-world financial dataset — from data cleaning and feature engineering to cluster validation and business interpretation.

**Open to freelance data science and ML projects** — feel free to reach out!
