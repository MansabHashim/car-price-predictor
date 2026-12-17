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
