"""
House Rent Price Analysis & Prediction
Full ML pipeline: data cleaning → EDA → feature engineering → model training → evaluation
Author: Praveena Ayyappan
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib
from pathlib import Path

from sklearn.model_selection  import train_test_split, cross_val_score
from sklearn.ensemble         import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model     import LinearRegression, Ridge
from sklearn.preprocessing    import StandardScaler, LabelEncoder
from sklearn.metrics          import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline         import Pipeline

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE      = Path(__file__).parent.parent
DATA_RAW  = BASE / "data" / "raw" / "house_rent_raw.csv"
DATA_PROC = BASE / "data" / "processed" / "house_rent_cleaned.csv"
FIG_DIR   = BASE / "reports" / "figures"
MODEL_DIR = BASE / "models"

FIG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ─── 1. Data Loading ─────────────────────────────────────────────────────────
def load_data(path: Path = DATA_RAW) -> pd.DataFrame:
    """Load dataset from CSV, with sample generation if file not found."""
    if path.exists():
        df = pd.read_csv(path)
    else:
        print("[INFO] Raw data not found — generating synthetic dataset...")
        df = _generate_synthetic_data()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    print(f"[DATA] Loaded {len(df):,} records | {df.shape[1]} features")
    return df


def _generate_synthetic_data(n: int = 10_000) -> pd.DataFrame:
    np.random.seed(42)
    cities     = ["Mumbai", "Bangalore", "Delhi", "Chennai", "Hyderabad", "Pune"]
    prop_types = ["1BHK", "2BHK", "3BHK", "4BHK", "Studio"]
    furnishing = ["Furnished", "Semi-Furnished", "Unfurnished"]

    city_mult  = {"Mumbai": 1.8, "Bangalore": 1.5, "Delhi": 1.6,
                  "Chennai": 1.2, "Hyderabad": 1.3, "Pune": 1.1}
    bhk_mult   = {"Studio": 0.6, "1BHK": 1.0, "2BHK": 1.6, "3BHK": 2.2, "4BHK": 3.0}
    furn_mult  = {"Unfurnished": 1.0, "Semi-Furnished": 1.15, "Furnished": 1.35}

    city     = np.random.choice(cities,     n)
    prop     = np.random.choice(prop_types, n)
    furn     = np.random.choice(furnishing, n)
    area     = np.random.randint(300, 3500, n)
    age      = np.random.randint(0, 25, n)
    floor    = np.random.randint(0, 30, n)
    parking  = np.random.randint(0, 3, n)
    gyms     = np.random.randint(0, 2, n)

    base_price = 8000
    rent = (
        base_price
        * np.array([city_mult[c] for c in city])
        * np.array([bhk_mult[b]  for b in prop])
        * np.array([furn_mult[f] for f in furn])
        * (area / 1000) ** 0.7
        * (1 - 0.01 * age)
        * (1 + 0.005 * floor)
        + np.random.normal(0, 2000, n)
    ).clip(3000, 200_000)

    return pd.DataFrame({
        "city": city, "property_type": prop, "furnishing_status": furn,
        "area_sqft": area, "property_age_years": age, "floor_number": floor,
        "parking_spaces": parking, "has_gym": gyms, "rent_price": rent.astype(int)
    })


# ─── 2. Data Cleaning ────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[CLEAN] Starting data cleaning...")
    original_len = len(df)

    # Drop exact duplicates
    df = df.drop_duplicates()

    # Drop rows missing the target
    df = df.dropna(subset=["rent_price"])

    # Fill numeric nulls with median
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # Fill categorical nulls with mode
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Remove outliers: rent_price (IQR method)
    Q1, Q3 = df["rent_price"].quantile([0.01, 0.99])
    df = df[(df["rent_price"] >= Q1) & (df["rent_price"] <= Q3)]

    DATA_PROC.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PROC, index=False)
    print(f"[CLEAN] {original_len:,} → {len(df):,} records after cleaning")
    return df.reset_index(drop=True)


# ─── 3. Exploratory Data Analysis ────────────────────────────────────────────
def run_eda(df: pd.DataFrame) -> None:
    print("\n[EDA] Running exploratory analysis...")

    # Price distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df["rent_price"], bins=50, color="#4F8EF7", edgecolor="white")
    axes[0].set_title("Rent Price Distribution", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Rent (₹)")
    axes[1].hist(np.log1p(df["rent_price"]), bins=50, color="#F7844F", edgecolor="white")
    axes[1].set_title("Log-transformed Rent", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("log(Rent + 1)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "price_distribution.png", dpi=150)
    plt.close()

    # City-wise median rent
    plt.figure(figsize=(10, 5))
    city_rent = df.groupby("city")["rent_price"].median().sort_values(ascending=False)
    sns.barplot(x=city_rent.index, y=city_rent.values, palette="Blues_d")
    plt.title("Median Rent by City", fontsize=14, fontweight="bold")
    plt.ylabel("Median Rent (₹)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "city_rent.png", dpi=150)
    plt.close()

    # Correlation heatmap
    num_df = df.select_dtypes(include=np.number)
    plt.figure(figsize=(10, 8))
    sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    plt.title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    print(f"[EDA] Figures saved to {FIG_DIR}")


# ─── 4. Feature Engineering ──────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["price_per_sqft"] = df["rent_price"] / df["area_sqft"]
    df["log_rent"]       = np.log1p(df["rent_price"])
    df["log_area"]       = np.log1p(df["area_sqft"])
    df["is_new_property"]= (df["property_age_years"] <= 3).astype(int)
    df["amenity_score"]  = df["parking_spaces"] + df["has_gym"] * 2

    le = LabelEncoder()
    for col in ["city", "property_type", "furnishing_status"]:
        df[col + "_enc"] = le.fit_transform(df[col])

    return df


# ─── 5. Model Training & Evaluation ─────────────────────────────────────────
def train_and_evaluate(df: pd.DataFrame) -> None:
    print("\n[MODEL] Training regression models...")

    feature_cols = [
        "area_sqft", "property_age_years", "floor_number",
        "parking_spaces", "has_gym", "log_area",
        "is_new_property", "amenity_score",
        "city_enc", "property_type_enc", "furnishing_status_enc"
    ]
    target = "log_rent"

    X = df[feature_cols]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression":    LinearRegression(),
        "Ridge Regression":     Ridge(alpha=10),
        "Random Forest":        RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting":    GradientBoostingRegressor(n_estimators=200, random_state=42),
    }

    results = {}
    best_model, best_r2 = None, -np.inf

    for name, model in models.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        pipe.fit(X_train, y_train)

        y_pred  = pipe.predict(X_test)
        r2      = r2_score(y_test, y_pred)
        rmse    = np.sqrt(mean_squared_error(y_test, y_pred))
        mae     = mean_absolute_error(y_test, y_pred)
        cv      = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")

        results[name] = {"R²": r2, "RMSE": rmse, "MAE": mae, "CV Mean": cv.mean()}
        print(f"  {name:<25} R²={r2:.3f}  RMSE={rmse:.4f}  CV={cv.mean():.3f}±{cv.std():.3f}")

        if r2 > best_r2:
            best_r2, best_model = r2, (name, pipe, X_test, y_test)

    # Save best model
    name, pipe, X_test, y_test = best_model
    joblib.dump(pipe, MODEL_DIR / "best_model.pkl")
    print(f"\n[MODEL] Best model: {name} | R²={best_r2:.3f} → saved to {MODEL_DIR}")

    # Feature importance plot (if tree-based)
    _plot_feature_importance(pipe, feature_cols, name)
    _plot_actual_vs_predicted(pipe, X_test, y_test)


def _plot_feature_importance(pipe, feature_cols, model_name):
    try:
        m = pipe.named_steps["model"]
        importances = m.feature_importances_
        fi = pd.Series(importances, index=feature_cols).sort_values(ascending=False)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=fi.values, y=fi.index, palette="viridis")
        plt.title(f"Feature Importance — {model_name}", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "feature_importance.png", dpi=150)
        plt.close()
    except AttributeError:
        pass


def _plot_actual_vs_predicted(pipe, X_test, y_test):
    y_pred = pipe.predict(X_test)
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, y_pred, alpha=0.4, color="#4F8EF7", edgecolors="white", s=30)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    plt.plot(lims, lims, "r--", linewidth=2, label="Perfect Prediction")
    plt.xlabel("Actual log(Rent)")
    plt.ylabel("Predicted log(Rent)")
    plt.title("Actual vs Predicted Rent", fontsize=14, fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()


# ─── Entry Point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    df = clean_data(df)
    run_eda(df)
    df = engineer_features(df)
    train_and_evaluate(df)
    print("\n✅ Pipeline complete. Check reports/figures/ and models/")
