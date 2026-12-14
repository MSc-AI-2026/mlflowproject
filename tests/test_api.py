import numpy as np
from fastapi.testclient import TestClient

from app import main


def missing_model_uri():
    raise FileNotFoundError("No selected model in API test.")


class StubModel:
    def predict(self, features):
        assert list(features.columns) == [
            "overall_qual",
            "gr_liv_area",
            "garage_cars",
            "total_bsmt_sf",
            "full_bath",
            "year_built",
            "neighborhood",
        ]
        assert len(features) == 1
        assert all(
            dtype.kind == "f"
            for dtype in features[
                [
                    "overall_qual",
                    "gr_liv_area",
                    "garage_cars",
                    "total_bsmt_sf",
                    "full_bath",
                    "year_built",
                ]
            ].dtypes
        )
        return np.array([42.5])


def test_predict_returns_model_prediction(monkeypatch):
    monkeypatch.setattr(main, "get_selected_model_uri", missing_model_uri)
    with TestClient(main.app) as client:
        monkeypatch.setattr(main, "model", StubModel())
        response = client.post(
            "/predict",
            json={
                "overall_qual": 7,
                "gr_liv_area": 1850,
                "garage_cars": 2,
                "total_bsmt_sf": 950,
                "full_bath": 2,
                "year_built": 2005,
                "neighborhood": "CollgCr",
            },
        )

    assert response.status_code == 200
    assert response.json() == {"predicted_sale_price": 42.5}


def test_predict_rejects_missing_features(monkeypatch):
    monkeypatch.setattr(main, "get_selected_model_uri", missing_model_uri)
    with TestClient(main.app) as client:
        response = client.post("/predict", json={})

    assert response.status_code == 422


def test_predict_reports_missing_model(monkeypatch):
    monkeypatch.setattr(main, "get_selected_model_uri", missing_model_uri)
    with TestClient(main.app) as client:
        response = client.post(
            "/predict",
            json={
                "overall_qual": 7,
                "gr_liv_area": 1850,
                "garage_cars": 2,
                "total_bsmt_sf": 950,
                "full_bath": 2,
                "year_built": 2005,
                "neighborhood": "CollgCr",
            },
        )

    assert response.status_code == 503
