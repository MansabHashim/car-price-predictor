"""Feature-matrix and prediction smoke tests (no network, no training)."""
from __future__ import annotations

import pandas as pd

from carpred.features import FEATURES, make_matrix
from carpred.predict import load_bundle, predict_one


def _rows() -> list[dict]:
    return [
        {
            "make": "Toyota", "model": "Corolla", "variant": "GLi 1.3 VVTi",
            "year": 2018, "mileage_km": 60_000, "engine_cc": 1300,
            "fuel": "Petrol", "transmission": "Manual", "city": "Lahore",
        },
        {
            "make": "Suzuki", "model": "Alto", "variant": "VXL AGS",
            "year": 2022, "mileage_km": 35_000, "engine_cc": 660,
            "fuel": "Petrol", "transmission": "Automatic", "city": "Islamabad",
        },
    ]


def test_make_matrix_has_expected_columns_and_categories():
    bundle = load_bundle()
    X = make_matrix(pd.DataFrame(_rows()), bundle["vocab"])
    assert list(X.columns) == FEATURES
    assert len(X) == 2
    assert str(X["make"].dtype) == "category"
    assert str(X["model"].dtype) == "category"
    assert X["mileage_km"].notna().all()
    assert (X["age"] >= 0).all()


def test_predict_one_returns_sane_estimate_and_interval():
    out = predict_one(_rows()[0])
    assert 100_000 < out["predicted_price"] < 100_000_000
    assert out["low"] < out["predicted_price"] < out["high"]
    assert out["confidence"] in {"high", "medium", "low"}
    assert out["median_ape"] > 0


def test_adaptive_intervals_are_calibrated_per_price_band():
    bundle = load_bundle()
    by_band = bundle["interval_by_band"]
    assert "global" in by_band
    for key in ("0", "1", "2", "3", "4"):
        assert key in by_band, key
        assert by_band[key]["rel_p10"] < 0 < by_band[key]["rel_p90"]
    # Cheap cars have proportionally wider errors than mid-range cars. The wide
    # band should produce a wider range and a lower confidence label.
    cheap = predict_one({
        "make": "Suzuki", "model": "Mehran", "variant": "VX", "year": 2005,
        "mileage_km": 90_000, "engine_cc": 800, "fuel": "Petrol",
        "transmission": "Manual", "city": "Lahore",
    }, bundle)
    mid = predict_one({
        "make": "Honda", "model": "Civic", "variant": "Oriel 1.8 i-VTEC CVT",
        "year": 2021, "mileage_km": 45_000, "engine_cc": 1800, "fuel": "Petrol",
        "transmission": "Automatic", "city": "Karachi",
    }, bundle)
    cheap_width = (cheap["high"] - cheap["low"]) / cheap["predicted_price"]
    mid_width = (mid["high"] - mid["low"]) / mid["predicted_price"]
    assert cheap_width > mid_width
    assert cheap["confidence"] in {"medium", "low"}
    assert mid["confidence"] == "high"


def test_unseen_categories_fall_back_to_other():
    bundle = load_bundle()
    row = dict(_rows()[0], make="Not A Real Make", model="Not A Real Model", variant=None)
    X = make_matrix(pd.DataFrame([row]), bundle["vocab"])
    assert X["make"].iat[0] == "__other__"
    assert X["model"].iat[0] == "__other__"
