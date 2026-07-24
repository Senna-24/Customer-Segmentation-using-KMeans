# 🎯 CustSeg — Customer Segmentation Engine

A professional **Streamlit** web application for unsupervised customer segmentation using **K-Means clustering**. Upload any customer CSV dataset, preprocess features, discover the optimal number of clusters with the Elbow Method, fit the model, and explore rich interactive dashboards with downloadable results.

---

## ✨ Features

| Feature | Details |
|---|---|
| 📤 CSV Upload | Upload any customer dataset or use the bundled Mall Customers sample |
| 🔧 Preprocessing Pipeline | Missing value imputation, label encoding, StandardScaler / MinMaxScaler / None |
| 🔬 EDA | Correlation heatmap, descriptive statistics, categorical summaries |
| 📈 Elbow Method | WCSS chart with auto-detected elbow point (kneedle algorithm) |
| 🎚️ K Selection | Interactive slider with live preview |
| 🤖 K-Means Clustering | Silhouette Score + Davies-Bouldin evaluation metrics |
| 🗺️ 2D & 3D Scatter Plots | Matplotlib cluster visualisations with centroid markers |
| 📦 Feature Distributions | Per-segment boxplots for all numeric features |
| 🕸️ Radar Chart | Normalised segment profile comparison across all features |
| 📊 Statistics Dashboard | KPI cards, size bar chart, grouped mean chart, centroid heatmap |
| 🎭 Persona Cards | Auto-named archetypes with marketing recommendations |
| 📥 Downloads | Clustered CSV + full Markdown analysis report |

---

## 🗂️ Project Structure

```
Customer-Segmentation/
│
├── app.py                        # Main Streamlit application
├── requirements.txt              # Python dependencies
├── README.md
│
├── dataset/
│   └── Mall_Customers.csv        # Sample dataset (200 customers)
│
├── models/
│   └── clustering.py             # Elbow method, K-Means, evaluation metrics
│
├── utils/
│   ├── utils.py                  # Page config, CSS, KPI cards, download helpers
│   ├── preprocessing.py          # Data loading, cleaning, encoding, scaling
│   ├── visualization.py          # All Matplotlib/Seaborn chart functions
│   └── report_generator.py       # Persona generation & Markdown report
│
├── scratch/
│   └── test_modules.py           # Integration sanity tests
│
├── reports/                      # Output reports directory
├── diagrams/                     # Architecture diagrams
└── screenshots/                  # UI screenshots
```

---

## 🚀 Quick Start

### 1. Create & activate a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

---

## 🧭 Navigation Guide

| Page | Purpose |
|------|---------|
| **📖 Project Overview** | Description, ML workflow steps, dataset info |
| **⚙️ Data Preprocessing & EDA** | Upload / select dataset, choose features, run preprocessing, explore correlations |
| **📈 Elbow Optimizer** | Plot WCSS curve, view auto-detected elbow, pick K |
| **🤖 K-Means Clustering** | Fit model, view 2D/3D scatter plots, feature distributions, centroid table |
| **📊 Segment Analytics Dashboard** | KPI metrics, radar chart, persona cards, downloads |

---

## 📊 Sample Dataset

The **Mall Customers** dataset (`dataset/Mall_Customers.csv`) contains 200 shopping-mall visitors:

| Column | Type | Description |
|--------|------|-------------|
| `CustomerID` | int | Unique identifier |
| `Gender` | str | Male / Female |
| `Age` | int | Customer age in years |
| `Annual Income (k$)` | int | Annual income in thousands USD |
| `Spending Score (1-100)` | int | Mall-assigned spending behaviour score |

**Recommended clustering features**: `Age`, `Annual Income (k$)`, `Spending Score (1-100)`

---

## 🧪 Running Tests

```bash
# From the project root directory
python scratch/test_modules.py
```

Runs a full integration test covering: data loading → preprocessing → elbow calculation → K-Means fitting → metric evaluation → centroid extraction → persona generation → markdown report.

---

## 🛠️ Tech Stack

- **[Streamlit](https://streamlit.io/)** — Interactive web dashboard framework  
- **[scikit-learn](https://scikit-learn.org/)** — K-Means, StandardScaler, evaluation metrics  
- **[Pandas](https://pandas.pydata.org/)** — Data manipulation  
- **[NumPy](https://numpy.org/)** — Numerical computing  
- **[Matplotlib](https://matplotlib.org/)** — 2D & 3D cluster visualisations  
- **[Seaborn](https://seaborn.pydata.org/)** — Statistical heatmaps and boxplots  
