"""FastAPI app: landing page + predictor, model dashboard, and JSON API.

Run:
    uvicorn app.main:app --host 0.0.0.0 --port 8000

Environment variables (all optional):
    PORT                 port uvicorn should listen on (Railway sets this)
    CARPRED_MODELS_DIR   directory holding model + report artifacts
    CARPRED_DATA_DIR     directory holding the processed dataset
    CARPRED_STATE_DIR    writable dir for live-validation results
"""
from __future__ import annotations

import json
import logging
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from carpred import config
from carpred.listings import find_comparables, load_listings, load_listings_meta
from carpred.predict import load_bundle, predict_one

log = logging.getLogger("carpred.app")

STATIC = Path(__file__).resolve().parent / "static"
DASHBOARD_JSON = config.DASHBOARD_PATH
VALIDATION_JSON = config.VALIDATION_PATH
VALIDATION_LIVE_JSON = config.VALIDATION_LIVE_PATH
_LIVE_LOCK = threading.Lock()
STARTED_AT = datetime.now(timezone.utc).isoformat(timespec="seconds")


@lru_cache(maxsize=1)
def _options_base() -> dict:
    """Option lists: precomputed options.json when present, else scan the CSV."""
    if config.OPTIONS_PATH.exists():
        return json.loads(config.OPTIONS_PATH.read_text())
    from carpred.options import build_options

    return build_options()


@lru_cache(maxsize=1)
def _options_payload() -> dict:
    metrics = load_bundle()["metrics"]
    base = dict(_options_base())
    base["metrics"] = {
        "n_rows": metrics["n_rows"],
        "mae": metrics["holdout"]["mae"],
        "median_ape": metrics["holdout"]["median_ape"],
        "within_10pct": metrics["holdout"]["within_10pct"],
        "within_20pct": metrics["holdout"]["within_20pct"],
        "r2": metrics["holdout"]["r2"],
        "trained_at": metrics["trained_at"],
        "baseline_mae": metrics["baseline_holdout"]["mae"],
        "baseline_median_ape": metrics["baseline_holdout"]["median_ape"],
        "improvement_pct": metrics["improvement_mae_pct_vs_baseline"],
        "n_features": metrics["n_features"],
        "n_members": metrics.get("n_members", 1),
    }
    return base


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm the model bundles and options cache so the first user request is fast.
    try:
        load_bundle()
        _options_payload()
        log.info("model and options preloaded")
    except Exception as exc:  # pragma: no cover - surfaces via /api/health
        log.warning("startup preload failed: %s", exc)
    try:
        load_listings()
        log.info("listings index preloaded")
    except FileNotFoundError:
        log.info("no listings index; predictions will omit market comparables")
    yield


app = FastAPI(title="PakWheels Car Price Predictor", version="0.3.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class CarInput(BaseModel):
    make: str
    model: str
    variant: str | None = None
    year: int = Field(ge=1990, le=2030)
    mileage_km: float = Field(default=0, ge=0, le=1_000_000)
    engine_cc: float | None = Field(default=None, ge=600, le=8000)
    fuel: str = "Petrol"
    transmission: str = "Manual"
    city: str = "Lahore"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/dashboard")
def dashboard_page() -> FileResponse:
    return FileResponse(STATIC / "dashboard.html")


@app.get("/favicon.ico", include_in_schema=False)
@app.get("/favicon.svg", include_in_schema=False)
def favicon() -> FileResponse:
    return FileResponse(STATIC / "favicon.svg", media_type="image/svg+xml")


@app.get("/api/health")
def health() -> dict:
    model_ok = config.MODEL_PATH.exists()
    loaded = False
    try:
        load_bundle()
        loaded = True
    except Exception:
        pass
    return {
        "ok": bool(model_ok and loaded),
        "model": config.MODEL_PATH.name,
        "model_exists": model_ok,
        "model_loaded": loaded,
        "started_at": STARTED_AT,
    }


@app.get("/api/options")
def options() -> dict:
    """Option lists + headline metrics for the calculator UI."""
    try:
        return _options_payload()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc))


def _comparables(payload: dict, result: dict, limit: int = 10) -> dict:
    """Real listings around a prediction; empty payload if the index is absent."""
    try:
        df = load_listings()
    except FileNotFoundError:
        return find_comparables(None, result["predicted_price"], result["low"], result["high"])
    return find_comparables(
        df,
        predicted=result["predicted_price"],
        low=result["low"],
        high=result["high"],
        make=payload.get("make"),
        model=payload.get("model"),
        year=payload.get("year"),
        city=payload.get("city"),
        limit=limit,
        meta=load_listings_meta(),
    )


@app.post("/api/predict")
def predict(car: CarInput) -> dict:
    payload = car.model_dump()
    if payload.get("variant") in (None, "", "Any"):
        payload["variant"] = None
    try:
        result = predict_one(payload)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc))
    return {"input": car.model_dump(), **result, "listings": _comparables(payload, result)}


@app.get("/api/listings")
def listings(
    low: float = Query(gt=0, description="Lower bound of the price range (PKR)"),
    high: float = Query(gt=0, description="Upper bound of the price range (PKR)"),
    make: str | None = None,
    model: str | None = None,
    year: int | None = Query(default=None, ge=1990, le=2030),
    city: str | None = None,
    limit: int = Query(default=10, ge=1, le=30),
) -> dict:
    """Real listings whose asking price sits in a range (no prediction needed)."""
    try:
        df = load_listings()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc))
    return find_comparables(
        df,
        predicted=(low + high) / 2,
        low=low,
        high=high,
        make=make,
        model=model,
        year=year,
        city=city,
        limit=limit,
        meta=load_listings_meta(),
    )


@app.get("/api/dashboard")
def dashboard_data() -> dict:
    if not DASHBOARD_JSON.exists():
        raise HTTPException(404, "Dashboard not built. Run `python -m carpred.dashboard`.")
    return json.loads(DASHBOARD_JSON.read_text())


@app.get("/api/validation")
def validation_data() -> dict:
    """Held-out validation sample (the honest 20% split)."""
    if not VALIDATION_JSON.exists():
        raise HTTPException(404, "No validation yet. Run `python -m carpred.validate`.")
    return json.loads(VALIDATION_JSON.read_text())


@app.get("/api/validation/live")
def validation_live_data() -> dict:
    """Most recent live PakWheels validation run, if one has been persisted."""
    if not VALIDATION_LIVE_JSON.exists():
        raise HTTPException(
            404,
            "No live validation yet. Click 'Fetch live PakWheels listings' to run one.",
        )
    return json.loads(VALIDATION_LIVE_JSON.read_text())


@app.post("/api/validate-live")
def validate_live(pages: int = Query(default=2, ge=1, le=5)) -> dict:
    """Fetch fresh PakWheels listings and compare model output to asking prices."""
    if not _LIVE_LOCK.acquire(blocking=False):
        raise HTTPException(409, "A live validation run is already in progress.")
    try:
        try:
            from carpred.validate import validate_live as run
        except ImportError as exc:  # pragma: no cover - optional crawler extra
            raise HTTPException(
                503,
                "Live validation dependencies are not installed "
                "(install the 'crawler' extra: selectolax).",
            ) from exc
        try:
            result = run(n_pages=max(1, min(pages, 5)))
        except Exception as exc:  # network / block / parse failures surface to UI
            raise HTTPException(502, f"Live validation failed: {exc}")
        result["persisted"] = True
        try:
            VALIDATION_LIVE_JSON.parent.mkdir(parents=True, exist_ok=True)
            VALIDATION_LIVE_JSON.write_text(json.dumps(result, indent=2))
        except OSError as exc:
            # Ephemeral / read-only filesystem: still return the fresh result.
            log.warning("could not persist live validation: %s", exc)
            result["persisted"] = False
        return result
    finally:
        _LIVE_LOCK.release()
