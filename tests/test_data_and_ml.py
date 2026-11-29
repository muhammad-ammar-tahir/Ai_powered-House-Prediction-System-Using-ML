"""
Automated Data & ML Pipeline Tests for PropertyAI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.inference import ModelUnavailableError, PropertyPricePredictor, convert_area_to_sqft
from src.preprocessing import (
    SQFT_PER_MARLA,
    assign_dedup_group_ids,
    clean_dataset,
    format_pkr_lakh_crore,
    load_and_clean_dataset,
    split_train_test_group_aware,
    validate_numeric_bounds,
)


def test_dataset_cleaning_and_missing_values() -> None:
    df = load_and_clean_dataset()
    assert len(df) == 5643
    assert df["neighbourhood"].isna().sum() == 0
    assert df["property_type"].isna().sum() == 0
    assert "Unknown" in set(df["property_type"].unique())
    # Casing normalization check
    assert "WAPDA Town" not in set(df["neighbourhood"].unique())


def test_duplicate_group_split_has_zero_leakage() -> None:
    df = load_and_clean_dataset()
    groups = assign_dedup_group_ids(df)
    train_df, test_df = split_train_test_group_aware(df, test_size=0.2, random_state=42)
    overlap = set(groups.loc[train_df.index]).intersection(set(groups.loc[test_df.index]))
    assert len(overlap) == 0
    assert len(train_df) + len(test_df) == len(df)


def test_numeric_validation_rejects_invalid_price_and_area() -> None:
    bad_price = pd.DataFrame([{"price_pkr": -100, "size_sqft": 1361.25, "size_marla": 5.0}])
    with pytest.raises(ValueError, match="price_pkr"):
        validate_numeric_bounds(bad_price)

    bad_area = pd.DataFrame([{"price_pkr": 10000000, "size_sqft": 0, "size_marla": 0}])
    with pytest.raises(ValueError, match="size_sqft"):
        validate_numeric_bounds(bad_area)


def test_area_conversion_and_pkr_formatting() -> None:
    assert convert_area_to_sqft(10, "Marla") == pytest.approx(10 * SQFT_PER_MARLA)
    assert convert_area_to_sqft(1, "Kanal") == pytest.approx(5445.0)
    assert convert_area_to_sqft(500, "Sq. Yd.") == pytest.approx(4500.0)
    assert "Crore" in format_pkr_lakh_crore(45_000_000)
    assert "Lakh" in format_pkr_lakh_crore(450_000)


def test_ml_models_load_and_predict_consistently() -> None:
    predictor = PropertyPricePredictor()
    assert predictor.is_model_available("Buy")
    assert predictor.is_model_available("Rent")

    res1 = predictor.predict(
        purpose="Buy",
        city="Lahore",
        neighbourhood="DHA Defence",
        location="DHA Phase 6, DHA Defence",
        beds=5,
        baths=6,
        area_value=20,
        area_unit="Marla",
    )
    res2 = predictor.predict(
        purpose="Buy",
        city="Lahore",
        neighbourhood="DHA Defence",
        location="DHA Phase 6, DHA Defence",
        beds=5,
        baths=6,
        area_value=20,
        area_unit="Marla",
    )
    assert res1["predicted_price_pkr"] == res2["predicted_price_pkr"]
    assert res1["predicted_price_pkr"] > 10_000_000
    assert "ExtraTrees" in res1["model_used"]

    rent_res = predictor.predict(
        purpose="Rent",
        city="Karachi",
        neighbourhood="DHA Defence",
        location="DHA Phase 6, DHA Defence",
        beds=4,
        baths=4,
        area_value=500,
        area_unit="Sq. Yd.",
    )
    assert 50_000 < rent_res["predicted_price_pkr"] < 5_000_000


def test_ml_handles_unseen_locations_and_extreme_inputs() -> None:
    predictor = PropertyPricePredictor()
    unseen = predictor.predict(
        purpose="Buy",
        city="Karachi",
        neighbourhood="Completely Unknown Society XYZ",
        location="Block 99, Completely Unknown Society XYZ",
        beds=4,
        baths=4,
        area_value=10,
        area_unit="Marla",
    )
    assert unseen["prediction_status"] == "success"
    assert unseen["predicted_price_pkr"] > 1_000_000

    extreme = predictor.predict(
        purpose="Rent",
        city="Lahore",
        neighbourhood="Gulberg",
        beds=11,
        baths=9,
        area_value=8,
        area_unit="Kanal",
    )
    assert np.isfinite(extreme["predicted_price_pkr"])
    assert extreme["predicted_price_pkr"] > 0


def test_missing_model_raises_unavailable_error(tmp_path) -> None:
    predictor = PropertyPricePredictor(models_dir=tmp_path)
    assert not predictor.is_model_available("Buy")
    with pytest.raises(ModelUnavailableError):
        predictor.predict(purpose="Buy", city="Lahore", area_value=5, area_unit="Marla")
