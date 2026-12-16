<div align="center">

# 🚗 Car Price Prediction Model

**A machine-learning web app that estimates used-car prices in US dollars from 24 vehicle specifications.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

</div>

---

## 📖 Overview

This project predicts the market price of a car from its brand, body style, engine
specifications, dimensions, performance figures, and fuel economy. It consists of:

- a **Flask web application** with an interactive form and live price estimate, and
- a **reproducible training script** that builds the complete scikit-learn pipeline
  from the raw CSV dataset.

The model is a `GradientBoostingRegressor` trained on `log(1 + price)` to handle the
right-skewed price distribution. All preprocessing (standard scaling for numeric
features, one-hot encoding for categorical features) is bundled inside the saved
pipeline, so training and serving use exactly the same transformations.

## ✨ Features

- 🎛️ **24 vehicle inputs** grouped into *The car*, *Size and weight*, *Engine*, and
  *Performance and economy*
- 💰 **Instant price estimate** with a likely price range and a visual position on the
  training-price scale
- 🧠 **Leakage-free pipeline** — encoder and scaler are fitted inside the model pipeline
- ✅ **Server-side validation** — required fields, numeric checks, integer checks,
  known categories, and reliability notes for out-of-range values
- 📱 **Responsive, accessible UI** — sticky result panel on desktop, keyboard focus
  states, `aria-invalid` feedback, reduced-motion support
- 🔁 **One-command retraining** — `python model.py` rebuilds `model_pipeline.pkl` and
  `model_meta.json`
- 🧪 **Automated test suite** — 22 pytest tests verify model/metadata consistency and
  API validation behaviour
- 🚀 **Production-ready serving** — Waitress is pinned in `requirements.txt` for running
  beyond the Flask development server

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, Flask |
| Machine Learning | scikit-learn (`GradientBoostingRegressor`, `Pipeline`, `ColumnTransformer`) |
| Data Processing | pandas, NumPy |
| Frontend | HTML5, Jinja2, vanilla JavaScript, CSS3 |
| Model Serialization | pickle (pipeline), JSON (metadata) |

## 📂 Project Structure

```
CarPricePredictionModel/
├── app.py                     # Flask app: form rendering and /predict API
├── model.py                   # Training and evaluation script
├── model_pipeline.pkl         # Trained pipeline (preprocessing + regressor)
├── model_meta.json            # Feature ranges, categories, metrics
├── CarPrice_Assignment.csv    # Dataset (205 cars, 26 columns)
├── requirements.txt           # Pinned runtime dependencies (incl. waitress)
├── requirements-dev.txt       # Test dependencies (pytest)
├── pytest.ini                 # Pytest configuration
├── tests/
│   ├── conftest.py            # Shared Flask client and fixtures
│   ├── test_artifacts.py      # Pipeline/meta/data consistency tests
│   └── test_api.py            # /predict validation and normalization tests
├── templates/
│   └── index.html             # Jinja2 page template
├── static/
│   ├── script.js              # Form submission and result rendering
│   ├── style.css              # Styling and responsive layout
│   └── images/bg.png          # Background image
├── README.md
├── LICENSE                    # MIT License
└── .gitignore
```

## 🚀 Getting Started

### Prerequisites

- Python **3.11+** (developed and tested on Python 3.12)
- `pip` and `venv` (included with standard Python installs)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/jainnnnn/Car-Price-Prediction-Model.git
cd Car-Price-Prediction-Model

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 3. Install runtime dependencies
pip install -r requirements.txt

# Optional: install test dependencies too
pip install -r requirements-dev.txt
```

### Run the App (Development)

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser. The form is pre-filled with typical
(median) values, so you can press **Estimate price** immediately and then adjust
specifications to see how the estimate changes.

### Run the App (Production / LAN)

Flask's built-in server is for development only. For anything beyond `127.0.0.1`, use
**Waitress** (already included in `requirements.txt` and works well on Windows):

```bash
waitress-serve --listen=127.0.0.1:5000 app:app
```

To expose it on your local network, bind to `0.0.0.0:5000` instead (or choose another
port). On Linux/macOS you can use Gunicorn instead:
`gunicorn --bind 0.0.0.0:5000 app:app`.

## ✅ Running Tests

The project ships with a pytest suite covering model artifact consistency and the API:

```bash
pip install -r requirements-dev.txt
pytest
```

What is tested:

- `tests/test_artifacts.py` — `model_pipeline.pkl` features match `model_meta.json`;
  encoder categories match the options exposed by the API/UI; numeric ranges, medians
  and price stats match the training split of `CarPrice_Assignment.csv`; all required
  log-scale and dollar-scale metrics exist and are finite.
- `tests/test_api.py` — `/predict` accepts every categorical option; trims whitespace
  and lower-cases category strings; rejects missing fields, empty strings, unknown
  categories, fractional values for integer fields, booleans, non-numeric values,
  non-object JSON, and malformed JSON with HTTP 400 + `error_fields`; returns notes for
  out-of-range values; verifies `low`/`high` use `expm1` consistently.

## 🧪 Model Details

### Dataset

- **Source:** `CarPrice_Assignment.csv`
- **Rows:** 205 cars, no missing values, no duplicate records
- **Target:** `price` (USD), transformed to `log(1 + price)` for training
- **Dropped:** `car_ID` (row identifier) and the model portion of `CarName`
  (only the cleaned brand is kept)

### Preprocessing & Training

| Step | Detail |
|---|---|
| Train/test split | 80/20 (`random_state=42`) → 164 train / 41 test |
| Numeric features (14) | `StandardScaler` |
| Categorical features (10) | `OneHotEncoder(handle_unknown="ignore")` |
| Regressor | `GradientBoostingRegressor(n_estimators=100, random_state=42)` |
| Target | `log1p(price)`; predictions converted back with `expm1` |

### Evaluation

Metrics are reported on both scales: the **log scale** (the target the model is trained
to minimise) and the **dollar scale** (predictions converted back with `expm1`).

| Metric | Held-out test split (41 cars) |
|---|---|
| R² (log price) | **0.944** |
| MAE (log) | 0.107 |
| RMSE (log) | 0.123 |
| R² (USD) | **0.939** |
| MAE (USD) | **$1,591** |
| RMSE (USD) | $2,199 |
| Median absolute error (USD) | $1,219 |

| Cross-validation (5 folds, full dataset, log price) | R² |
|---|---|
| Shuffled `KFold(shuffle=True, random_state=42)` | **0.916 ± 0.021** |
| `GroupKFold` grouped by brand (unseen brands) | **0.741 ± 0.206** |

> **Why report both CV numbers?** The dataset is ordered by manufacturer, so shuffled
> folds give a representative mix of cars and estimate performance on similar brands
> (R² ≈ 0.92). Grouped-by-brand folds hold out entire manufacturers and estimate
> performance on genuinely new brands (R² ≈ 0.74) — noticeably lower. The single 41-car
> test split (R² ≈ 0.94) is closest to the shuffled-CV result.

### Limitations

- The estimate is the **median** price on a log scale, not the expected mean price.
- The `low`/`high` range is `±1 × RMSE(log)` — a rough log-space band, **not** a
  calibrated prediction interval or quantile range. On the test split it covered only
  **61%** of cars (not the ~68% a true ±1σ interval would imply). The API supplies
  `low`/`high` for convenience, not as a statistical guarantee.
- Predictions are unreliable outside the feature ranges seen during training; the API
  returns a note when this happens.
- The model is trained on 205 cars and is intended for demonstration and educational use.

## 🔌 API Reference

### `POST /predict`

Accepts a JSON object with all 24 feature values and returns a price estimate.
Categorical strings are trimmed and lower-cased (so `" Toyota "` is accepted as
`"toyota"`), and integer fields must be whole numbers.

**Request**

```json
{
  "brand": "toyota", "carbody": "sedan", "doornumber": "four", "drivewheel": "fwd",
  "enginelocation": "front", "symboling": 1, "wheelbase": 97.0, "carlength": 173.2,
  "carwidth": 65.5, "carheight": 54.1, "curbweight": 2414, "fueltype": "gas",
  "aspiration": "std", "enginetype": "ohc", "cylindernumber": "four",
  "enginesize": 120, "fuelsystem": "mpfi", "boreratio": 3.31, "stroke": 3.29,
  "compressionratio": 9.0, "horsepower": 95, "peakrpm": 5200, "citympg": 24,
  "highwaympg": 30
}
```

**Success response** — `200 OK`

```json
{
  "ok": true,
  "price": 9037.22,
  "low": 7989.78,
  "high": 10221.96,
  "notes": []
}
```

**Error response** — `400 Bad Request`

```json
{
  "ok": false,
  "errors": ["Horsepower must be a whole number."],
  "error_fields": ["horsepower"]
}
```

| Field | Type | Description |
|---|---|---|
| `ok` | boolean | Whether prediction succeeded |
| `price` | number | Point estimate in USD |
| `low`, `high` | number | Approximate likely price range in USD (`±1 × RMSE(log)`, not calibrated) |
| `notes` | string[] | Non-fatal warnings (e.g. value outside training range) |
| `errors` | string[] | Human-readable validation errors |
| `error_fields` | string[] | Input names corresponding to each error |

## 🔁 Retraining the Model

The trained artefacts are committed, so retraining is optional. To rebuild them from
scratch:

```bash
python model.py
```

This reads `CarPrice_Assignment.csv`, applies brand-name corrections, trains the full
pipeline, prints evaluation metrics, and overwrites `model_pipeline.pkl` and
`model_meta.json`. Restart the Flask app afterwards to load the new model.

## 🤝 Screenshots
<img width="1900" height="1078" alt="Screenshot 2026-12-16 204634" src="https://github.com/user-attachments/assets/72ea909a-b4b3-47ff-b0b3-8454b4ad364f" />

<img width="1896" height="1078" alt="Screenshot 2026-12-16 204649" src="https://github.com/user-attachments/assets/b28966a0-72b0-4db2-bdeb-4b5781a4e452" />

<img width="1896" height="1078" alt="Screenshot 2026-12-16 204703" src="https://github.com/user-attachments/assets/c8247e62-0dff-48c2-aa1e-fa65f3620ff2" />

## 📄 License

This project is released under the **MIT License**. See the `LICENSE` file for details.
