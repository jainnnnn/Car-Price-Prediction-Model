# Car Price Prediction Model

A small Flask web app that estimates the price of a used car in US dollars using a
gradient boosting model trained on 205 cars from the CarPrice Assignment dataset.

## Project structure

```
app.py                  Flask app: serves the form and the /predict JSON endpoint
model.py                Trains the model and writes the model artefacts
model_pipeline.pkl      Trained scikit-learn pipeline (preprocessing + regressor)
model_meta.json         Feature ranges, category options and evaluation metrics
CarPrice_Assignment.csv Training data
templates/index.html    Page template (Jinja2)
static/script.js        Frontend logic (fetch /predict, render result)
static/style.css        Styling
requirements.txt        Python dependencies
```

## Setup

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run the app

```powershell
.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000 and press **Estimate price**. The form starts with
typical (median) values for every field.

## Retrain the model (optional)

The trained artefacts are already committed. To rebuild them:

```powershell
.venv\Scripts\python.exe model.py
```

`model.py` reads `CarPrice_Assignment.csv`, drops `car_ID`, extracts and cleans the
brand from `CarName`, trains a `GradientBoostingRegressor` on `log(1 + price)` inside a
scikit-learn pipeline (`StandardScaler` + `OneHotEncoder`), evaluates it, and overwrites
`model_pipeline.pkl` and `model_meta.json`.

## Prediction API

`POST /predict` with a JSON object containing all 24 feature values, e.g.:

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

Response:

```json
{"ok": true, "price": 9037.22, "low": 7989.78, "high": 10221.96, "notes": []}
```

Invalid input returns HTTP 400 with `{"ok": false, "errors": [...], "error_fields": [...]}`.
Out-of-range values are accepted with a reliability note.

## Model notes

- Target is log-transformed, so `price` estimates the median price; `low`/`high` are a
  rough `±1 × RMSE(log)` band (not a calibrated prediction interval).
- Test split: R² ≈ 0.94 on log price, MAE ≈ $1,590. 5-fold cross-validation (folds are
  not shuffled, which makes its estimate pessimistic) gives R² ≈ 0.77.
- `app.run()` starts Flask's development server; for production use a WSGI server
  (e.g. `waitress-serve --listen=127.0.0.1:5000 app:app`).

## Screenshots

![alt text](image.png)
![alt text](image-1.png)
![alt text](image-2.png)