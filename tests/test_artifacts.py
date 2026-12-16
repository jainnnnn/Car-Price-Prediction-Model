import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

BRAND_FIXES = {
    "alfa-romero": "alfa-romeo",
    "maxda": "mazda",
    "porcshce": "porsche",
    "toyouta": "toyota",
    "vokswagen": "volkswagen",
    "vw": "volkswagen",
}

REQUIRED_METRIC_KEYS = [
    "r2", "r2_log", "mae_log", "rmse_log",
    "r2_usd", "mae_usd", "rmse_usd", "medae_usd",
    "cv_r2_mean", "cv_r2_std", "cv_grouped_r2_mean", "cv_grouped_r2_std",
]


@pytest.fixture(scope="module")
def model():
    with open(ROOT / "model_pipeline.pkl", "rb") as f:
        return pickle.load(f)


@pytest.fixture(scope="module")
def meta():
    with open(ROOT / "model_meta.json") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def raw_df():
    return pd.read_csv(ROOT / "CarPrice_Assignment.csv")


@pytest.fixture(scope="module")
def train_df(raw_df):
    """Reproduce model.py's cleaning and the exact 80/20 training split."""
    df = raw_df.drop(columns=["car_ID"])
    df["brand"] = (
        df["CarName"].str.strip().str.split().str[0].str.lower().replace(BRAND_FIXES)
    )
    df = df.drop(columns=["CarName"])
    df["price_log"] = np.log1p(df["price"])
    X = df.drop(columns=["price", "price_log"])
    y = df["price_log"]
    X_train, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train


def test_pipeline_feature_names_match_meta(model, meta):
    features = list(model.feature_names_in_)
    meta_features = set(meta["numeric"]) | set(meta["categorical"])
    assert len(features) == len(set(features)) == 24
    assert set(features) == meta_features
    assert set(meta["numeric"]).isdisjoint(meta["categorical"])


def test_encoder_categories_match_meta_options(model, meta):
    pre = model.named_steps["preprocessor"]
    cat_encoder = pre.named_transformers_["cat"]
    cat_cols = list(cat_encoder.feature_names_in_)
    assert set(cat_cols) == set(meta["categorical"])

    for col, categories in zip(cat_cols, cat_encoder.categories_):
        options = meta["categorical"][col]["options"]
        assert sorted(map(str, categories)) == sorted(options), col
        assert meta["categorical"][col]["default"] in options, col


def test_numeric_metadata_matches_training_split(meta, raw_df, train_df):
    assert meta["n_rows"] == len(raw_df)
    assert meta["target"] == "log1p(price)"
    assert set(meta["numeric"]) == set(train_df.select_dtypes(include="number").columns)

    for col, info in meta["numeric"].items():
        assert info["min"] == pytest.approx(train_df[col].min()), col
        assert info["max"] == pytest.approx(train_df[col].max()), col
        assert info["median"] == pytest.approx(train_df[col].median()), col
        assert info["min"] <= info["median"] <= info["max"], col
        assert isinstance(info["is_int"], bool)
        assert info["is_int"] == pd.api.types.is_integer_dtype(train_df[col]), col


def test_categorical_metadata_matches_training_split(meta, train_df):
    for col in ["fueltype", "aspiration", "doornumber", "carbody", "drivewheel",
                "enginelocation", "enginetype", "cylindernumber", "fuelsystem", "brand"]:
        expected = sorted(train_df[col].astype(str).unique())
        assert meta["categorical"][col]["options"] == expected, col
        assert meta["categorical"][col]["default"] in expected, col


def test_price_metadata_matches_csv(meta, raw_df):
    price = raw_df["price"]
    assert meta["price"]["min"] == pytest.approx(price.min())
    assert meta["price"]["median"] == pytest.approx(price.median())
    assert meta["price"]["max"] == pytest.approx(price.max())


def test_metrics_present_and_sane(meta):
    metrics = meta["metrics"]
    for key in REQUIRED_METRIC_KEYS:
        assert key in metrics, key
        assert np.isfinite(metrics[key]), key
    assert 0 < metrics["r2_log"] < 1
    assert 0 < metrics["r2_usd"] < 1
    assert 0 < metrics["cv_r2_mean"] < 1
    assert 0 < metrics["cv_r2_std"] < metrics["cv_r2_mean"]
    assert metrics["cv_r2_mean"] != pytest.approx(metrics["cv_grouped_r2_mean"], abs=1e-6)
    assert "shuffle=True" in metrics["cv_folds"]

    interval = meta["interval"]
    assert interval["calibrated"] is False
    assert interval["kind"] == "approx_log_rmse"
    assert 0 <= interval["test_coverage"] <= 1


def test_pipeline_predicts_on_meta_defaults(model, meta):
    row = {}
    for col, info in meta["numeric"].items():
        row[col] = info["median"]
    for col, info in meta["categorical"].items():
        row[col] = info["default"]

    frame = pd.DataFrame([row], columns=list(model.feature_names_in_))
    log_price = float(model.predict(frame)[0])
    assert np.isfinite(log_price)
    price = float(np.expm1(log_price))
    assert meta["price"]["min"] <= price <= meta["price"]["max"]
