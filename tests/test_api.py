"""API contract tests for the FastAPI app."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_pages_render(client):
    for path in ("/", "/dashboard"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert "Car Price" in r.text
        assert "/static/site.css" in r.text


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["model"] == "price_model.joblib"


def test_options(client):
    r = client.get("/api/options")
    assert r.status_code == 200
    body = r.json()
    assert "Toyota" in body["makes"]
    assert "Corolla" in body["models_by_make"]["Toyota"]
    assert body["metrics"]["n_rows"] > 0
    assert 0 < body["metrics"]["median_ape"] < 1


def test_predict(client):
    payload = {
        "make": "Toyota", "model": "Corolla", "variant": "GLi 1.3 VVTi",
        "year": 2018, "mileage_km": 60000, "engine_cc": 1300,
        "fuel": "Petrol", "transmission": "Manual", "city": "Lahore",
    }
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_price"] > 0
    assert body["low"] <= body["predicted_price"] <= body["high"]
    assert body["input"]["make"] == "Toyota"


def test_predict_includes_market_listings(client):
    payload = {
        "make": "Toyota", "model": "Corolla", "variant": "GLi 1.3 VVTi",
        "year": 2018, "mileage_km": 60000, "engine_cc": 1300,
        "fuel": "Petrol", "transmission": "Manual", "city": "Lahore",
    }
    body = client.post("/api/predict", json=payload).json()
    listings = body["listings"]
    rows = listings["rows"]
    assert len(rows) == 10
    summary = listings["summary"]
    assert summary["count_in_range"] > 0
    assert summary["total_indexed"] > 60_000
    assert summary["snapshot_at"]  # crawl timestamp shown in the UI
    same = [x for x in rows if x["match"] == "same model"]
    assert 0 < len(same) <= 6
    for x in rows:
        assert x["url"].startswith("https://www.pakwheels.com/used-cars/")
        assert isinstance(x["price"], int) and x["price"] > 0
        # anything not flagged in_range must be flagged honestly
        if not x["in_range"]:
            assert not (body["low"] <= x["price"] <= body["high"])
    assert any(body["low"] <= x["price"] <= body["high"] for x in rows)


def test_listings_endpoint(client):
    r = client.get("/api/listings", params={"low": 4_300_000, "high": 5_100_000,
                                            "make": "Toyota", "model": "Corolla",
                                            "year": 2018, "city": "Lahore"})
    assert r.status_code == 200
    body = r.json()
    assert len(body["rows"]) == 10
    assert body["summary"]["count_in_range"] > 1_000
    median = body["summary"]["median_in_range"]
    assert 4_300_000 <= median <= 5_100_000
    # every returned listing is a PakWheels ad, and out-of-range ones are rare
    assert all(r["url"].startswith("https://www.pakwheels.com/used-cars/") for r in body["rows"])
    assert sum(r["in_range"] for r in body["rows"]) >= 9

    assert client.get("/api/listings", params={"low": 1}).status_code == 422
    assert client.get("/api/listings").status_code == 422


def test_predict_validation_rejects_bad_year(client):
    payload = {
        "make": "Toyota", "model": "Corolla", "year": 1900,
        "mileage_km": 0, "city": "Lahore",
    }
    assert client.post("/api/predict", json=payload).status_code == 422


def test_dashboard_and_validation_payloads(client):
    d = client.get("/api/dashboard")
    assert d.status_code == 200
    dash = d.json()
    for key in ("metrics", "scatter", "by_band", "history", "worst_misses"):
        assert key in dash

    v = client.get("/api/validation")
    assert v.status_code == 200
    val = v.json()
    assert val["source"] == "holdout"
    assert val["summary"]["n"] > 0
    assert isinstance(val["rows"], list)


def test_holdout_report_is_read_from_models_dir(tmp_path, monkeypatch):
    """Regression: the container sets CARPRED_STATE_DIR=/app/state, and the baked
    holdout report must still be found next to the model (it used to 404)."""
    import importlib

    from carpred import config as cfg

    monkeypatch.setenv("CARPRED_STATE_DIR", str(tmp_path / "state"))
    try:
        reloaded = importlib.reload(cfg)
        assert reloaded.VALIDATION_PATH.parent == reloaded.MODELS_DIR
        assert reloaded.VALIDATION_PATH.exists()
        assert reloaded.VALIDATION_LIVE_PATH.parent == tmp_path / "state"
    finally:
        monkeypatch.delenv("CARPRED_STATE_DIR", raising=False)
        importlib.reload(cfg)
