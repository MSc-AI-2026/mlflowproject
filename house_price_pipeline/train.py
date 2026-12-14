"""Train model configurations and record each experiment in MLflow."""

from __future__ import annotations

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from house_price_pipeline.config import (
    CATEGORICAL_FEATURES,
    DATASET_NAME,
    EXPERIMENT_NAME,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    SELECTION_METRIC,
    TARGET_COLUMN,
    TRACKING_URI,
)
from house_price_pipeline.data import load_dataset

PARAMETER_CONFIGS = [
    {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1},
    {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 2},
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 3},
]
RANDOM_STATE = 42


def train_models() -> list[str]:
    """Fit three configurations and return their completed MLflow run IDs."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    features, target = load_dataset()
    if len(features) < 10:
        raise ValueError("At least 10 dataset rows are required for training.")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    cross_validation = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    run_ids: list[str] = []

    for configuration in PARAMETER_CONFIGS:
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    SimpleImputer(strategy="median"),
                    NUMERIC_FEATURES,
                ),
                (
                    "categorical",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            (
                                "onehot",
                                OneHotEncoder(handle_unknown="ignore"),
                            ),
                        ]
                    ),
                    CATEGORICAL_FEATURES,
                ),
            ]
        )
        model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "regressor",
                    RandomForestRegressor(
                        **configuration,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        with mlflow.start_run(
            run_name=(
                f"random-forest-{configuration['n_estimators']}-"
                f"{configuration['max_depth'] or 'unlimited'}"
            )
        ) as run:
            cv_scores = cross_val_score(
                model,
                x_train,
                y_train,
                cv=cross_validation,
                scoring="neg_root_mean_squared_error",
                n_jobs=1,
            )
            model.fit(x_train, y_train)
            predictions = model.predict(x_test)

            mlflow.log_params(configuration)
            mlflow.log_params(
                {
                    "model_type": "RandomForestRegressor",
                    "dataset": DATASET_NAME,
                    "random_state": RANDOM_STATE,
                    "selection_metric": SELECTION_METRIC,
                    "feature_count": len(FEATURE_COLUMNS),
                    "target": TARGET_COLUMN,
                    "features": ",".join(FEATURE_COLUMNS),
                }
            )
            mlflow.log_metrics(
                {
                    "cv_rmse": float(-np.mean(cv_scores)),
                    "test_rmse": float(
                        np.sqrt(mean_squared_error(y_test, predictions))
                    ),
                    "test_mae": float(mean_absolute_error(y_test, predictions)),
                    "test_r2": float(r2_score(y_test, predictions)),
                }
            )
            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=x_train.head(3),
                serialization_format="pickle",
            )
            run_ids.append(run.info.run_id)

    return run_ids


def main() -> None:
    run_ids = train_models()
    from house_price_pipeline.select_model import select_best_model

    best_run_id, model_uri = select_best_model()
    print(f"Logged {len(run_ids)} MLflow runs.")
    print(f"Selected run: {best_run_id}")
    print(f"Selected model URI: {model_uri}")


if __name__ == "__main__":
    main()
