"""FastAPI service that serves predictions from the selected MLflow model."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Any

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from house_price_pipeline.config import FEATURE_COLUMNS, NUMERIC_FEATURES
from house_price_pipeline.select_model import get_selected_model_uri

logger = logging.getLogger(__name__)
model: Any | None = None


class HouseFeatures(BaseModel):
    """Input features for one house-price estimate."""

    model_config = ConfigDict(extra="forbid")

    overall_qual: int = Field(ge=1, le=10, description="Overall material and finish quality.")
    gr_liv_area: float = Field(gt=0, description="Above-ground living area in square feet.")
    garage_cars: float = Field(ge=0, description="Garage capacity in cars.")
    total_bsmt_sf: float = Field(ge=0, description="Total basement area in square feet.")
    full_bath: int = Field(ge=0, description="Number of full bathrooms above grade.")
    year_built: int = Field(ge=1800, description="Original construction year.")
    neighborhood: str = Field(description="Physical location within Ames.")


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model
    try:
        model_uri = get_selected_model_uri()
    except FileNotFoundError as error:
        logger.warning("%s", error)
        model = None
    else:
        model = mlflow.pyfunc.load_model(model_uri)
        logger.info("Loaded selected model from %s", model_uri)
    yield
    model = None


app = FastAPI(
    title="House Price Prediction API",
    description="Predict house price per unit area using the selected MLflow model.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str | bool]:
    """Report API health and whether a model is currently available."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(features: HouseFeatures) -> dict[str, float]:
    """Predict the house price per unit area for a single feature record."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="No model is loaded. Train the pipeline before requesting predictions.",
        )

    feature_frame = pd.DataFrame(
        [features.model_dump()],
        columns=FEATURE_COLUMNS,
    )
    feature_frame[NUMERIC_FEATURES] = feature_frame[NUMERIC_FEATURES].astype(
        "float64"
    )
    prediction = model.predict(feature_frame)
    return {"predicted_sale_price": float(prediction[0])}
