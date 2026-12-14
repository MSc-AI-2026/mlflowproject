"""Load and validate the local House Prices CSV files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from house_price_pipeline.config import (
    FEATURE_COLUMNS,
    TEST_DATA_FILE,
    TRAIN_DATA_FILE,
    TARGET_COLUMN,
)

SOURCE_COLUMNS = {
    "overall_qual": "OverallQual",
    "gr_liv_area": "GrLivArea",
    "garage_cars": "GarageCars",
    "total_bsmt_sf": "TotalBsmtSF",
    "full_bath": "FullBath",
    "year_built": "YearBuilt",
    "neighborhood": "Neighborhood",
    TARGET_COLUMN: "SalePrice",
}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {path}. Expected the local House Prices "
            "CSV files under data/house_pricing_prediction/."
        )

    return pd.read_csv(path, na_values=["NA"])


def _extract_features(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    required_columns = [SOURCE_COLUMNS[column] for column in FEATURE_COLUMNS]
    missing_columns = sorted(set(required_columns).difference(frame.columns))
    if missing_columns:
        raise ValueError(
            f"Dataset file {path} is missing required feature columns: "
            + ", ".join(missing_columns)
        )

    features = frame.loc[:, required_columns].copy()
    features.columns = FEATURE_COLUMNS
    for column in FEATURE_COLUMNS[:-1]:
        features[column] = pd.to_numeric(
            features[column], errors="raise"
        ).astype("float64")
    return features


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Load labeled training data from the supplied local CSV."""
    frame = _read_csv(TRAIN_DATA_FILE)
    if SOURCE_COLUMNS[TARGET_COLUMN] not in frame.columns:
        raise ValueError(
            f"Training data {TRAIN_DATA_FILE} must include the "
            f"{SOURCE_COLUMNS[TARGET_COLUMN]} target column."
        )
    features = _extract_features(frame, TRAIN_DATA_FILE)
    target = frame[SOURCE_COLUMNS[TARGET_COLUMN]]
    target = pd.to_numeric(target, errors="raise")
    if target.isna().any() or not np.isfinite(target.to_numpy()).all():
        raise ValueError("Training data contains missing or non-finite target values.")
    return features, target


def load_inference_data() -> pd.DataFrame:
    """Load the separate competition test CSV for unseen inference."""
    return _extract_features(_read_csv(TEST_DATA_FILE), TEST_DATA_FILE)
