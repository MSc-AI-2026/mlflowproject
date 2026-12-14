"""Airflow DAG for training candidate models and selecting the best run."""

from datetime import datetime

from airflow.decorators import dag, task


@dag(
    dag_id="house_price_pipeline",
    description="Train MLflow runs and select the best house-price model.",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    tags=["mlflow", "house-prices"],
)
def house_price_pipeline():
    @task
    def train_candidate_models() -> list[str]:
        from house_price_pipeline.train import train_models

        return train_models()

    @task
    def select_best_candidate(run_ids: list[str]) -> str:
        if not run_ids:
            raise RuntimeError("Training completed without returning any MLflow runs.")

        from house_price_pipeline.select_model import select_best_model

        run_id, model_uri = select_best_model()
        print(f"Selected run {run_id}: {model_uri}")
        return model_uri

    select_best_candidate(train_candidate_models())


house_price_pipeline()
