"""Select the best completed run and persist its MLflow model URI."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import mlflow

from house_price_pipeline.config import (
    ARTIFACTS_DIR,
    EXPERIMENT_NAME,
    MODEL_URI_ENV,
    MODEL_URI_FILE,
    SELECTION_METRIC,
    TRACKING_URI,
)


def select_best_model() -> tuple[str, str]:
    """Select the run with the lowest cross-validation RMSE."""
    mlflow.set_tracking_uri(TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(
            f"MLflow experiment {EXPERIMENT_NAME!r} does not exist. "
            "Run training before model selection."
        )

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{SELECTION_METRIC} ASC"],
    )
    if runs.empty or runs[f"metrics.{SELECTION_METRIC}"].isna().all():
        raise RuntimeError(
            f"No finished runs with metric {SELECTION_METRIC!r} were found "
            f"in experiment {EXPERIMENT_NAME!r}."
        )

    best_run = runs.iloc[0]
    run_id = str(best_run["run_id"])
    model_uri = f"runs:/{run_id}/model"
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=ARTIFACTS_DIR,
        delete=False,
    ) as temporary_file:
        temporary_file.write(model_uri + "\n")
        temporary_path = Path(temporary_file.name)
    os.replace(temporary_path, MODEL_URI_FILE)
    return run_id, model_uri


def get_selected_model_uri() -> str:
    """Resolve the API model URI from an override or the selection file."""
    override = os.getenv(MODEL_URI_ENV)
    if override:
        return override
    if not MODEL_URI_FILE.is_file():
        raise FileNotFoundError(
            f"No selected model URI at {MODEL_URI_FILE}. "
            "Run `python -m house_price_pipeline.train` first."
        )
    model_uri = MODEL_URI_FILE.read_text(encoding="utf-8").strip()
    if not model_uri:
        raise ValueError(f"The selected model URI file {MODEL_URI_FILE} is empty.")
    return model_uri


def main() -> None:
    run_id, model_uri = select_best_model()
    print(f"Selected run: {run_id}")
    print(f"Selected model URI: {model_uri}")


if __name__ == "__main__":
    main()
