# House Price Prediction Pipeline

This project trains and serves a house-price regression model. Apache Airflow
orchestrates training and model selection, MLflow tracks the experiments, and
FastAPI exposes the selected model for local inference.

The project uses the local Ames House Prices data in
`data/house_pricing_prediction/`. No data download is performed.

## Project structure

```text
.
├── app/
│   └── main.py                         # FastAPI app and POST /predict
├── dags/
│   └── house_price_pipeline.py         # Airflow orchestration DAG
├── house_price_pipeline/
│   ├── config.py                       # Shared paths, features, and settings
│   ├── data.py                         # Local CSV loading and validation
│   ├── train.py                        # Train and log model runs
│   └── select_model.py                 # Choose and persist the best run
├── data/
│   └── house_pricing_prediction/
│       ├── House_train.csv              # Labeled training data
│       ├── House_test.csv               # Unlabeled inference data
│       └── data_description.txt
├── tests/
│   └── test_api.py
├── requirements.txt
├── requirements-dev.txt
└── requirements-airflow.txt
```

## Prerequisites and setup

The training and API dependencies can run in a virtual environment. Airflow
3.1.3 additionally requires Python 3.10–3.13; Python 3.14 is not supported by
this Airflow release. For Airflow, create a Python 3.13 environment as shown
below.

Set up the training/API environment from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install Python 3.13 with `uv` (this does not change the system `python3`
command), create a dedicated Airflow environment, and install Airflow and the
project dependencies with Airflow's matching constraints:

```bash
uv python install 3.13
uv venv --python 3.13 .venv-airflow
source .venv-airflow/bin/activate
python --version
uv pip install --python .venv-airflow/bin/python \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.1.3/constraints-3.13.txt \
  -r requirements-airflow.txt -r requirements.txt
```

The activated environment should report Python 3.13.x. The system command
`python3 --version` can continue to report 3.14.4; it does not need to change.

The Airflow release pin is in `requirements-airflow.txt`. See the
[Airflow installation guide](https://airflow.apache.org/docs/apache-airflow/stable/installation/installing-from-pypi.html)
for details on supported Python versions and constraints.

## Train and track experiments

Run the training and selection workflow directly:

```bash
python -m house_price_pipeline.train
```

This reads `data/house_pricing_prediction/House_train.csv`, creates a
reproducible train/holdout split, imputes missing feature values, encodes the
categorical neighborhood, and evaluates three Random Forest configurations
using cross-validation. Each configuration is logged as a separate MLflow run
with its hyperparameters, cross-validation RMSE, holdout RMSE/MAE/R², and
trained model artifact. The run with the lowest cross-validation RMSE is
selected, and its model URI is written to `artifacts/best_model_uri.txt`.
`House_test.csv` is kept separate from training and can be used as an
additional unseen inference dataset; it is not used to evaluate or fit models.

View the runs in the MLflow UI:

```bash
mlflow ui --backend-store-uri "$(python -c 'from house_price_pipeline.config import TRACKING_URI; print(TRACKING_URI)')"
```

Then open <http://127.0.0.1:5000>.

## Run with Airflow

Activate `.venv-airflow`, then start its local standalone services from the
repository root:

```bash
export AIRFLOW_HOME="$PWD/airflow"
export PYTHONPATH="$PWD"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__DAG_PROCESSOR__DAGS_FOLDER="$PWD/dags"
airflow standalone
```

Open the Airflow URL printed by the command, enable `house_price_pipeline`,
and trigger a DAG run. It has separate training and best-model-selection
tasks. Keep Airflow, MLflow, and the API pointed at the same project directory
and `MLFLOW_TRACKING_URI`; Airflow workers must also be able to access the
project's data and artifact paths.

## Serve predictions

After a successful training run or Airflow DAG run, start the API from the
repository root:

```bash
uvicorn app.main:app --reload
```

Swagger UI: <http://127.0.0.1:8000/docs>

Endpoint: `POST http://127.0.0.1:8000/predict`

Example request (use a new combination of values rather than copying a row
from either CSV):

```json
{
  "overall_qual": 9,
  "gr_liv_area": 2450,
  "garage_cars": 3,
  "total_bsmt_sf": 1820,
  "full_bath": 3,
  "year_built": 2018,
  "neighborhood": "Somerst"
}
```

Example response:

```json
{
  "predicted_sale_price": 285000.0
}
```

The prediction is in the dataset's price-per-unit-area units. The example
value above is illustrative; the actual response depends on the trained model.
If the model has not yet been trained, `/predict` returns HTTP 503 with an
instruction to train it first.

## Configuration

All settings are optional environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `MLFLOW_TRACKING_URI` | `<project-root>/mlflow.db` | SQLite MLflow tracking store |
| `MLFLOW_EXPERIMENT_NAME` | `ames-house-price-regression` | Experiment name |
| `DATA_DIR` | `<project-root>/data` | Parent of `house_pricing_prediction/` |
| `ARTIFACTS_DIR` | `<project-root>/artifacts` | Selected model URI file |
| `MODEL_URI` | Selected URI file | Override model URI loaded by the API |

The training CSV must contain `SalePrice`; the inference CSV must not contain
it. Both files need the Ames House Prices columns used by the model:
`OverallQual`, `GrLivArea`, `GarageCars`, `TotalBsmtSF`, `FullBath`,
`YearBuilt`, and `Neighborhood`. Keep the same tracking URI and shared paths in
training, Airflow, MLflow UI, and the API. The dataset, MLflow store, and
generated artifacts are excluded from Git.
The model artifact uses Python pickle serialization; only load artifacts from
your own trusted MLflow tracking store.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Assignment evidence

Capture and include these items in the project submission:

- MLflow UI showing at least three completed runs with parameters and metrics.
- The selected best run/model, optionally with a successful Airflow DAG run.
- A successful Swagger UI `/predict` request and response for an unseen input.
- Public repository link and a short demonstration video.
