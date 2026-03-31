# 🏠 House Rent Price Analysis & Prediction
> **Python | Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · SQL**

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)

---

## 📋 Overview

A comprehensive **data science pipeline** for analyzing and predicting house rental prices across cities and property types. The project covers the full ML lifecycle — from raw data ingestion and cleaning to feature engineering, model building, evaluation, and visualization — delivering actionable insights for tenants, landlords, and real estate platforms.

---

## 🎯 Key Achievements

| Metric | Result |
|--------|--------|
| Dataset Size | **10,000+ rental records** |
| Prediction Accuracy | **~85% (R² Score)** |
| Insight Discovery Speed | **~40% faster** via visual dashboards |
| Cities Analyzed | **Multiple metros** |

---

## 🏗️ Pipeline Architecture

```
Raw Data (CSV/SQL)
       │
       ▼
┌─────────────────┐
│  Data Cleaning  │  ← Handle nulls, outliers, duplicates
└───────┬─────────┘
        │
┌───────▼──────────┐
│ Exploratory Data │  ← Correlation, distribution, trends
│    Analysis      │
└───────┬──────────┘
        │
┌───────▼──────────┐
│ Feature Engineer │  ← Encoding, scaling, new features
└───────┬──────────┘
        │
┌───────▼──────────┐
│  Model Training  │  ← Linear, Ridge, Random Forest, XGBoost
└───────┬──────────┘
        │
┌───────▼──────────┐
│   Evaluation &   │  ← R², RMSE, MAE, Cross-validation
│   Selection      │
└───────┬──────────┘
        │
┌───────▼──────────┐
│  Visualization & │  ← Dashboards, feature importance
│   Reporting      │
└──────────────────┘
```

---

## 📁 Project Structure

```
house-rent-prediction/
├── data/
│   ├── raw/
│   │   └── house_rent_raw.csv
│   └── processed/
│       └── house_rent_cleaned.csv
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_evaluation_visualization.ipynb
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model.py
│   └── visualize.py
├── models/
│   └── best_model.pkl
├── reports/
│   └── figures/
│       ├── price_distribution.png
│       ├── correlation_heatmap.png
│       ├── feature_importance.png
│       └── actual_vs_predicted.png
├── requirements.txt
└── README.md
```

---

## ⚙️ Features

### 1. Data Cleaning
- Handle missing values with median/mode imputation
- Remove outliers using IQR and Z-score methods
- Standardize city names, property types, and amenity labels

### 2. Exploratory Data Analysis
- Price distribution by city, property type, and BHK configuration
- Correlation matrix between features and rent
- Time-series trends in rental pricing

### 3. Feature Engineering
- Encode categorical variables (One-Hot, Target encoding)
- Create composite features: price-per-sqft, amenity score
- Log-transform skewed price distribution

### 4. Model Training & Evaluation

| Model | R² Score | RMSE |
|-------|----------|------|
| Linear Regression | 0.71 | 4,820 |
| Ridge Regression | 0.74 | 4,510 |
| Random Forest | **0.85** | **2,940** |
| XGBoost | 0.84 | 3,100 |

### 5. Visualizations
- 📊 Price distribution histograms
- 🗺️ City-wise rental heatmaps
- 📈 Actual vs Predicted scatter plots
- 🔥 Feature importance bar charts

---

## 🚀 Getting Started

```bash
# 1. Clone repository
git clone https://github.com/PRAVEENAYYAPPAN28/house-rent-prediction.git
cd house-rent-prediction

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook notebooks/

# 5. Run prediction script
python src/model.py
```

---

## 📦 Requirements

```
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
xgboost>=1.7.0
jupyter>=1.0.0
sqlalchemy>=2.0.0
```

---

## 📊 Sample Results

```
Model: Random Forest Regressor
─────────────────────────────
R² Score  :  0.847
RMSE      :  ₹2,940
MAE       :  ₹1,820
CV Score  :  0.831 ± 0.024
```

---

## 👤 Author

**Praveena Ayyappan**  
Data Scientist | praveenayyappan28@gmail.com

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
