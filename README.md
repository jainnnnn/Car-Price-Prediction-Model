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
├── requirements.txt           # Pinned Python dependencies
├── templates/
│   └── index.html             # Jinja2 page template
├── static/
│   ├── script.js              # Form submission and result rendering
│   ├── style.css              # Styling and responsive layout
│   └── images/bg.png          # Background image
├── screenshots/               # Additional screenshots
├── image.png                  # README screenshots
├── image-1.png
├── image-2.png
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

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the App

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser. The form is pre-filled with typical
(median) values, so you can press **Estimate price** immediately and then adjust
specifications to see how the estimate changes.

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

| Metric | Held-out test split | 5-fold cross-validation |
|---|---|---|
| R² | **0.944** | **0.768** |
| MAE (log) | 0.107 | — |
| RMSE (log) | 0.123 | — |
| MAE (USD) | **~$1,591** | — |

> **Why is CV lower than the test score?** The dataset is ordered by manufacturer, and
> the CV folds are not shuffled, so some folds contain brands the model has never seen.
> This makes the CV score a conservative estimate. A shuffled 5-fold CV gives R² ≈ 0.92;
> grouped-by-brand CV gives R² ≈ 0.74, which reflects performance on genuinely new brands.

### Limitations

- The estimate is the **median** price on a log scale, not the expected mean price.
- The `low`/`high` range is an approximate `±1 × RMSE(log)` band, **not** a calibrated
  prediction interval.
- Predictions are unreliable outside the feature ranges seen during training; the API
  returns a note when this happens.
- The model is trained on 205 cars and is intended for demonstration and educational use.

## 🔌 API Reference

### `POST /predict`

Accepts a JSON object with all 24 feature values and returns a price estimate.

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
| `low`, `high` | number | Approximate likely price range in USD |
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

## 📸 Screenshots

| Input form — top | Input form — bottom |
|---|---|
| ![Input form, top](image.png) | ![Input form, bottom](image-1.png) |

**Estimate result**

![Price estimate result](image-2.png)

## 🤝 Contributing

Issues and pull requests are welcome. For major changes, please open an issue first to
discuss what you would like to change.

## 📄 License

This project is released under the **MIT License**. See the `LICENSE` file for details.
