"""Shared configuration for training, orchestration, and model serving."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data")).expanduser()
ARTIFACTS_DIR = Path(
    os.getenv("ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")
).expanduser()
TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').resolve()}",
)
EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME", "ames-house-price-regression"
)
MODEL_URI_ENV = "MODEL_URI"
MODEL_URI_FILE = ARTIFACTS_DIR / "best_model_uri.txt"

DATASET_NAME = "House Prices: Advanced Regression Techniques"
DATASET_DIR = DATA_DIR / "house_pricing_prediction"
TRAIN_DATA_FILE = DATASET_DIR / "House_train.csv"
TEST_DATA_FILE = DATASET_DIR / "House_test.csv"

FEATURE_COLUMNS = [
    "overall_qual",
    "gr_liv_area",
    "garage_cars",
    "total_bsmt_sf",
    "full_bath",
    "year_built",
    "neighborhood",
]
NUMERIC_FEATURES = FEATURE_COLUMNS[:-1]
CATEGORICAL_FEATURES = ["neighborhood"]
TARGET_COLUMN = "sale_price"
SELECTION_METRIC = "cv_rmse"
