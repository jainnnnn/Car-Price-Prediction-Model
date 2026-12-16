import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "CarPrice_Assignment.csv"
PIPELINE_PATH = BASE_DIR / "model_pipeline.pkl"
META_PATH = BASE_DIR / "model_meta.json"

df = pd.read_csv(DATA_PATH)
print(df.head())

# Misspelled brand names found in the CarName column
BRAND_FIXES = {
    "alfa-romero": "alfa-romeo",
    "maxda": "mazda",
    "porcshce": "porsche",
    "toyouta": "toyota",
    "vokswagen": "volkswagen",
    "vw": "volkswagen",
}

# car_ID is just a row number, so drop it
df = df.drop(columns=["car_ID"])

# CarName = "<brand> <model>". Keep the brand, drop the rest.
df["brand"] = (
    df["CarName"].str.strip().str.split().str[0].str.lower().replace(BRAND_FIXES)
)
df = df.drop(columns=["CarName"])

# Price is right-skewed, so predict log(1 + price)
df["price_log"] = np.log1p(df["price"])

# Split X and y
X = df.drop(columns=["price", "price_log"])
y = df["price_log"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Identify numerical and categorical columns
numerical_cols = X.select_dtypes(include="number").columns.tolist()
categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

# Preprocessing: scale numbers, one-hot encode categories
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

# Create the pipeline
gb_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", GradientBoostingRegressor(n_estimators=100, random_state=42)),
    ]
)

# Train the model
gb_pipeline.fit(X_train, y_train)

# Make predictions
y_pred = gb_pipeline.predict(X_test)

# Evaluate the model — log scale (what the model optimises) and dollar scale
r2_log = float(r2_score(y_test, y_pred))
mae_log = float(mean_absolute_error(y_test, y_pred))
rmse_log = float(np.sqrt(mean_squared_error(y_test, y_pred)))

y_test_usd = np.expm1(y_test)
y_pred_usd = np.expm1(y_pred)
r2_usd = float(r2_score(y_test_usd, y_pred_usd))
mae_usd = float(mean_absolute_error(y_test_usd, y_pred_usd))
rmse_usd = float(np.sqrt(mean_squared_error(y_test_usd, y_pred_usd)))
medae_usd = float(median_absolute_error(y_test_usd, y_pred_usd))

# Shuffled 5-fold CV so every fold sees a representative mix of cars
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_r2 = cross_val_score(gb_pipeline, X, y, cv=kf, scoring="r2")

# Grouped-by-brand CV: how well does it do on brands it has never seen?
gkf = GroupKFold(n_splits=5)
cv_r2_grouped = cross_val_score(
    gb_pipeline, X, y, cv=gkf, groups=X["brand"], scoring="r2"
)

# Empirical coverage of the approximate +-1 RMSE(log) band on the test split
interval_coverage = float(np.mean(np.abs(y_test - y_pred) <= rmse_log))

print("Gradient Boosting Model Performance (test split)")
print(f"R^2 Score (log)  : {r2_log:.4f}   R^2 (USD): {r2_usd:.4f}")
print(f"MAE (log)        : {mae_log:.4f}")
print(f"RMSE (log)       : {rmse_log:.4f}")
print(f"MAE (USD)        : {mae_usd:,.0f}")
print(f"RMSE (USD)       : {rmse_usd:,.0f}")
print(f"MedAE (USD)      : {medae_usd:,.0f}")
print(f"Shuffled 5-fold CV R^2 : {cv_r2.mean():.4f} +/- {cv_r2.std():.4f}")
print(f"Grouped 5-fold CV R^2  : {cv_r2_grouped.mean():.4f} +/- {cv_r2_grouped.std():.4f}")
print(f"+-1 RMSE(log) band covers {interval_coverage * 100:.0f}% of test rows")


# Save the fitted pipeline object
with open(PIPELINE_PATH, "wb") as f:
    pickle.dump(gb_pipeline, f)

meta = {
    "n_rows": int(len(df)),
    "target": "log1p(price)",
    "metrics": {
        # log scale (what the model is trained to minimise)
        "r2": r2_log,
        "r2_log": r2_log,
        "mae_log": mae_log,
        "rmse_log": rmse_log,
        # dollar scale (expm1-transformed predictions)
        "r2_usd": r2_usd,
        "mae_usd": mae_usd,
        "rmse_usd": rmse_usd,
        "medae_usd": medae_usd,
        # cross-validation on the full dataset (log scale)
        "cv_folds": "KFold(n_splits=5, shuffle=True, random_state=42)",
        "cv_r2_mean": float(cv_r2.mean()),
        "cv_r2_std": float(cv_r2.std()),
        "cv_grouped_folds": "GroupKFold(n_splits=5) grouped by brand",
        "cv_grouped_r2_mean": float(cv_r2_grouped.mean()),
        "cv_grouped_r2_std": float(cv_r2_grouped.std()),
    },
    "interval": {
        "kind": "approx_log_rmse",
        "description": "low/high = expm1(log_price -/+ 1 * rmse_log)",
        "test_coverage": interval_coverage,
        "calibrated": False,
        "note": (
            "Rough log-space band using +-1 RMSE(log), not a calibrated prediction "
            "interval or quantile range. On the test split it covered "
            f"{interval_coverage * 100:.0f}% of cars."
        ),
    },
    "price": {
        "min": float(df["price"].min()),
        "median": float(df["price"].median()),
        "max": float(df["price"].max()),
    },
    # Feature ranges and categories come from the training split only, so every
    # option the UI offers is one the fitted encoder/scaler actually saw.
    "numeric": {
        col: {
            "min": float(X_train[col].min()),
            "max": float(X_train[col].max()),
            "median": float(X_train[col].median()),
            "is_int": bool(pd.api.types.is_integer_dtype(X_train[col])),
        }
        for col in numerical_cols
    },
    "categorical": {
        col: {
            "options": sorted(X_train[col].astype(str).unique().tolist()),
            "default": str(X_train[col].mode().iloc[0]),
        }
        for col in categorical_cols
    },
}
with open(META_PATH, "w") as f:
    json.dump(meta, f, indent=2)

print(f"Saved {PIPELINE_PATH.name} and {META_PATH.name}")