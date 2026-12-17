"""Tests for the listings index and comparable-listing selection."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from carpred import config
from carpred.listings import SAME_MODEL_CAP, find_comparables, load_listings


def _row(i, make, model, year, city, price, variant="V", mileage=50000):
    return {
        "url": f"https://www.pakwheels.com/used-cars/ad-{i}",
        "make": make, "model": model, "variant": variant, "year": year,
        "city": city, "price": float(price), "mileage_km": float(mileage),
        "engine_cc": 1300.0, "fuel": "Petrol", "transmission": "Manual",
        "body_type": "Sedan",
    }


def _frame(rows):
    return pd.DataFrame(rows)


def test_caps_same_model_and_fills_with_other_cars():
    # 20 same-model cars right on the estimate, 5 other cars nearby.
    rows = [_row(i, "Toyota", "Corolla", 2018, "Lahore", 4_700_000) for i in range(20)]
    rows += [_row(100 + i, "Honda", "Civic", 2018, "Lahore", 4_750_000 + i * 1000) for i in range(5)]
    out = find_comparables(
        _frame(rows), 4_700_000, 4_300_000, 5_100_000,
        make="Toyota", model="Corolla", year=2018, city="Lahore",
    )
    assert len(out["rows"]) == 10
    same = [r for r in out["rows"] if r["match"] == "same model"]
    assert len(same) == SAME_MODEL_CAP
    assert len(out["rows"]) - len(same) == 4
    assert all(r["in_range"] for r in out["rows"])
    assert out["summary"]["count_in_range"] == 25
    assert out["summary"]["same_model_in_range"] == 20


def test_tops_up_with_nearest_outside_range_and_flags_it():
    rows = [
        _row(1, "Suzuki", "Mehran", 2010, "Lahore", 900_000),    # same model, below range
        _row(2, "Suzuki", "Mehran", 2010, "Lahore", 1_050_000),  # same model, in range
        _row(3, "Toyota", "Corolla", 2012, "Lahore", 1_100_000), # other make, in range
        _row(4, "Suzuki", "Alto", 2012, "Lahore", 1_500_000),    # same make, above range
        _row(5, "Toyota", "Corolla", 2012, "Lahore", 9_000_000), # far away
    ]
    out = find_comparables(
        _frame(rows), 1_100_000, 1_000_000, 1_150_000,
        make="Suzuki", model="Mehran", year=2010, city="Lahore",
    )
    # In-range cars first (same model, then others), then nearest top-ups.
    prices = [r["price"] for r in out["rows"]]
    assert prices == [1_050_000, 1_100_000, 900_000, 1_500_000, 9_000_000]
    flags = {r["price"]: r["in_range"] for r in out["rows"]}
    assert flags == {1_050_000: True, 1_100_000: True, 900_000: False,
                     1_500_000: False, 9_000_000: False}
    assert out["summary"]["count_in_range"] == 2


def test_empty_and_missing_columns_are_tolerated():
    assert find_comparables(None, 1e6, 9e5, 1.1e6)["rows"] == []
    assert find_comparables(_frame([]), 1e6, 9e5, 1.1e6)["rows"] == []
    # No make/model known still returns cars in range.
    rows = [_row(1, "Suzuki", "Alto", 2015, "Karachi", 2_000_000)]
    out = find_comparables(_frame(rows), 2_000_000, 1_900_000, 2_100_000)
    assert len(out["rows"]) == 1 and out["rows"][0]["match"] == "other make"


def test_rows_are_json_safe():
    rows = [_row(1, "Toyota", "Corolla", 2018, "Lahore", 4_700_000, variant=None)]
    rows[0]["mileage_km"] = np.nan
    out = find_comparables(
        _frame(rows), 4_700_000, 4_000_000, 5_000_000,
        make="Toyota", model="Corolla", year=2018, city="Lahore",
    )
    blob = json.dumps(out)  # numpy scalars / NaN would raise or emit NaN
    assert "NaN" not in blob
    row = json.loads(blob)["rows"][0]
    assert row["variant"] is None and row["mileage_km"] is None
    assert row["price"] == 4_700_000


def test_baked_index_matches_dataset_shape():
    assert config.LISTINGS_PATH.exists(), "run `python -m carpred.listings`"
    df = load_listings()
    assert len(df) > 60_000
    for col in ("url", "make", "model", "year", "city", "price", "mileage_km"):
        assert col in df.columns
    assert df["price"].gt(0).all()
    assert df["url"].str.startswith("https://www.pakwheels.com/").all()
