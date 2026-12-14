import pandas as pd

from house_price_pipeline import data


def test_loads_local_training_and_inference_csvs(tmp_path, monkeypatch):
    feature_values = {
        "OverallQual": [7, 5],
        "GrLivArea": [1850, 1300],
        "GarageCars": [2, 1],
        "TotalBsmtSF": [950, 700],
        "FullBath": [2, 1],
        "YearBuilt": [2005, 1970],
        "Neighborhood": ["CollgCr", "NAmes"],
    }
    train_path = tmp_path / "House_train.csv"
    test_path = tmp_path / "House_test.csv"
    pd.DataFrame({**feature_values, "SalePrice": [250000, 150000]}).to_csv(
        train_path, index=False
    )
    pd.DataFrame(feature_values).to_csv(test_path, index=False)
    monkeypatch.setattr(data, "TRAIN_DATA_FILE", train_path)
    monkeypatch.setattr(data, "TEST_DATA_FILE", test_path)

    features, target = data.load_dataset()
    inference_features = data.load_inference_data()

    assert features.columns.tolist() == [
        "overall_qual",
        "gr_liv_area",
        "garage_cars",
        "total_bsmt_sf",
        "full_bath",
        "year_built",
        "neighborhood",
    ]
    assert target.tolist() == [250000, 150000]
    assert inference_features.shape == (2, 7)
    assert features["gr_liv_area"].dtype == "float64"
    assert "sale_price" not in inference_features.columns
