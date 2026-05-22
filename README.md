# Lab 1: Data Visualization, Data Preprocessing & Statistical Analysis

**Course:** Data Science / Machine Learning  
**Author:** Sreesh Sattiyamourthy
**Tools:** Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Jupyter Notebook

---

## Purpose

This lab demonstrates a full exploratory data analysis (EDA) pipeline on a retail sales dataset. The goal was to move from raw, messy data through to clean, scaled, and statistically characterized data — covering four main areas:

1. **Data Collection** — loading and inspecting a dataset
2. **Data Visualization** — surfacing patterns and anomalies through charts
3. **Data Preprocessing** — handling missing values, outliers, scaling, and reduction
4. **Statistical Analysis** — quantifying distribution, spread, and relationships

The dataset used is a synthetic retail sales record of 300 daily transactions across five product categories (Electronics, Clothing, Food, Books, Sports) and four regions — designed to mimic realistic data quality issues.

---

## Key Insights

### Visualizations

**Scatter Plot (Sales vs. Profit)**  
A clear positive relationship exists between sales revenue and profit. Electronics and Sports transactions cluster in the upper range, while Books and Food sit lower. A small group of extreme outliers (sales above $2,000) stood out immediately and were addressed in preprocessing.

**Line Plot (Daily Sales Trend)**  
Day-to-day sales are volatile, but the 7-day rolling average reveals a mild upward trend through mid-year followed by a plateau. Occasional spikes likely correspond to weekends or promotions — a pattern worth investigating with richer temporal data.

**Bar Chart (Average Sales by Category)**  
Electronics leads average sales by a visible margin, followed by Sports and Clothing. Food and Books consistently trail. This suggests resource allocation and promotional focus should skew toward higher-performing categories.

**Histogram (Sales Distribution)**  
Sales approximate a normal distribution centred around $500, but the mean slightly exceeds the median, confirming a right skew driven by outliers. The bulk of transactions fall between $300–$700, making that the "normal" operating range.

**Box Plot (Sales by Region)**  
Median sales are nearly identical across all four regions (~$490–$510), meaning geography alone does not explain revenue differences. However, the East and West regions show wider interquartile ranges, indicating greater variability — possibly due to differing product mixes or customer segments.

**Pie Chart (Sales Share by Category)**  
Revenue is distributed almost evenly across all five categories (~20% each), indicating a well-diversified product portfolio with no dangerous over-reliance on a single category.

### Statistical Measures

- **Central tendency:** Mean sales (~$497) and median (~$492) are close, confirming near-symmetry after outlier removal. Electronics mode and median both exceed other categories.
- **Dispersion:** Sales standard deviation of ~$140 reflects meaningful spread around the mean. The IQR (~$190) shows the middle 50% of transactions are well-contained, with outliers being the primary source of range inflation.
- **Correlation:** Sales and Profit carry a strong positive correlation (~0.85) — expected, since profit is derived from sales. Units Sold and Unit Price show a moderate negative correlation, consistent with the economic principle that lower-priced goods move in higher volumes.

---

## Challenges & Decisions

**Synthetic data design**  
Real-world datasets from Kaggle or Data.gov were considered, but a synthetic dataset was chosen to allow precise control over missing value rates (~8%), outlier injection (5 extreme values), and column relevance — making the preprocessing steps more instructive and reproducible.

**Pandas 3.x compatibility**  
The `fillna(method="ffill")` syntax was deprecated in Pandas 3.0. This surfaced during notebook execution and was resolved by switching to the newer `.ffill()` and `.bfill()` chained methods — a good reminder to always verify library versions before writing data wrangling code.

**Outlier handling strategy**  
IQR was chosen over standard deviation for outlier detection because the Sales column was not perfectly normal (right-skewed), making the IQR method more robust. The decision was to remove outliers entirely rather than cap/winsorize them, since the synthetic context did not require preserving those extreme records.

**Choosing what to drop for dimensionality reduction**  
`Discount_Pct` was dropped as the least analytically distinct column — its effect is already partially captured in the Profit column. In a real project this decision would warrant more rigorous feature importance analysis before any column removal.

**Scaling choices**  
Both Min-Max and Z-score scaling were applied to Sales and Profit to demonstrate the difference: Min-Max is preferred when the downstream model assumes bounded inputs (e.g. neural networks), while Z-score is better when normality is assumed (e.g. linear regression). Discretization of Sales into tiers (Low / Medium / High / Premium) was added to support potential future categorical analysis.
