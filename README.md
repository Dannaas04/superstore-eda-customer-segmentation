# 🛒 Superstore EDA & Customer Segmentation

An end-to-end data science project that transforms raw retail transaction data into actionable customer segments using unsupervised machine learning.

---

## 📌 Project Overview

This notebook analyzes the **Superstore sales dataset** to uncover business insights and automatically group customers by behavior — helping stakeholders understand *who* their customers are and *how* to target them differently.

The project covers the full data science workflow: raw data → cleaning → exploration → machine learning → business-ready output.

---

## 🎯 Business Questions Answered

- Which product categories and sub-categories drive the most revenue and profit?
- How have sales trended over time?
- Can we automatically identify distinct customer types without labeled data?
- What does each customer segment look like, and how should the business treat them differently?

---

## 🗂️ Dataset

**Source:** [Superstore Sales Dataset](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final)  
**Size:** ~10,000 orders | 21 columns  
**Fields include:** Order Date, Customer ID, Category, Sub-Category, Sales, Profit, Discount, Ship Mode, Region

---

## 🔧 Technical Skills Demonstrated

| Area | Details |
|---|---|
| **Data Cleaning** | Duplicate removal, date parsing, missing value handling, feature validation |
| **Feature Engineering** | Profit margin calculation, RFM metrics (Recency, Frequency, Monetary), log transforms to reduce skew |
| **EDA & Visualization** | Sales by category, monthly sales trends, top sub-categories by profit — using `matplotlib` & `seaborn` |
| **Unsupervised ML** | KMeans clustering with automated `k` selection via silhouette score (tested k=2–10) |
| **Model Evaluation** | Silhouette score, elbow method (inertia), cluster size analysis |
| **Cluster Profiling** | Business-friendly A/B/C/D labeling, mean metric comparison across segments |

---

## 🧠 Methodology

### 1. Data Cleaning & Wrangling
- Removed duplicates and parsed date columns
- Engineered `Profit Margin`, `Order Year`, `Order Month`, `Order Quarter`
- Handled edge cases (zero/negative sales, infinite profit margins)

### 2. Exploratory Data Analysis
- Visualized sales by category, monthly revenue trends, and top profitable sub-categories
- Identified seasonality and performance outliers

### 3. Customer Segmentation (KMeans Clustering)
Built an **RFM+ feature matrix** per customer:

| Feature | Description |
|---|---|
| `Monetary` | Total sales revenue |
| `Frequency` | Number of unique orders |
| `RecencyDays` | Days since last purchase |
| `Profit` | Total profit generated |
| `ProfitMargin` | Average profit margin (%) |
| `AvgDiscount` | Average discount applied |

Applied **log transforms + StandardScaler** before clustering to normalize distributions.

Selected optimal `k` by maximizing silhouette score across k=2 to k=10, then labeled clusters **A, B, C…** ranked by average spend.

---

## 📊 Output Files

| File | Description |
|---|---|
| `superstore_analysis.png` | 2×2 EDA dashboard |
| `silhouette_vs_k.png` | Silhouette score by k |
| `elbow_vs_k.png` | Inertia elbow plot |
| `cluster_sizes.png` | Customer count per segment |
| `cluster_metric_comparison.png` | Mean metrics across all segments |
| `customer_segments.csv` | Full customer-level data with cluster labels |

---

## 🛠️ Tech Stack

- **Python 3**
- `pandas`, `numpy` — data manipulation
- `matplotlib`, `seaborn` — visualization
- `scikit-learn` — KMeans, StandardScaler, silhouette score

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/superstore-eda-customer-segmentation.git
cd superstore-eda-customer-segmentation

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

# 3. Add your dataset
# Place superstore.csv in the project root
# (or update FILE_PATH in the notebook config)

# 4. Run the notebook
jupyter notebook project.ipynb
```

---

## 💡 Key Takeaways

- Customers naturally cluster into distinct behavioral groups that differ significantly in spend, profitability, and discount sensitivity
- A silhouette-driven approach removes the guesswork from choosing the number of segments
- Log-transforming skewed financial features meaningfully improves cluster separation
- RFM remains a powerful, interpretable framework for retail customer analysis

---

## 📁 Project Structure

```
superstore-eda-customer-segmentation/
│
├── project.ipynb               # Main analysis notebook
├── superstore.csv              # Raw dataset (not included — see link above)
├── customer_segments.csv       # Output: labeled customer segments
├── superstore_analysis.png     # Output: EDA dashboard
├── silhouette_vs_k.png         # Output: cluster selection plot
├── elbow_vs_k.png              # Output: elbow method plot
├── cluster_sizes.png           # Output: segment size chart
├── cluster_metric_comparison.png  # Output: segment comparison chart
└── README.md
```

---

*Built with Python · scikit-learn · pandas · matplotlib*
