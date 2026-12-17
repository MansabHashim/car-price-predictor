"""Load the trained model and predict prices for new feature sets."""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config
from .features import band_index, make_matrix

# Every field the model may look at. Anything omitted falls back to a neutral
# value inside ``base_features`` (``__other__`` for categories, NaN/0 numeric).
ROW_FIELDS = [
    "make", "model", "variant", "city", "fuel", "transmission",
    "year", "mileage_km", "mileage_missing", "engine_cc", "is_imported_model",
    "body_type", "assembly",
]


def _fill_model_meta(df: pd.DataFrame, meta: dict | None) -> pd.DataFrame:
    """Impute model-determined fields (body type, assembly) from the corpus."""
    if not meta:
        return df
    keys = (df["make"].astype(str).str.strip() + "|"
            + df["model"].astype(str).str.strip())
    for col in ("body_type", "assembly"):
        if col not in df.columns:
            df[col] = None
        vals = keys.map(lambda k: (meta.get(k) or {}).get(col))
        missing = df[col].isna() | (df[col].astype(str).str.strip().isin(["", "None", "nan"]))
        df.loc[missing, col] = vals[missing]
    return df


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No model at {config.MODEL_PATH}. Run `python -m carpred.train` first."
        )
    return joblib.load(config.MODEL_PATH)


def predict_frame(df: pd.DataFrame, bundle: dict | None = None) -> np.ndarray:
    """Batch prediction (PKR) for a frame of raw feature columns."""
    bundle = bundle or load_bundle()
    df = _fill_model_meta(df.copy(), bundle.get("model_meta"))
    X = make_matrix(df, bundle["vocab"])
    models = bundle.get("models") or [bundle["model"]]
    log_pred = np.mean([m.predict(X) for m in models], axis=0)
    return np.clip(np.expm1(log_pred), 1, None)


def predict_one(features: dict, bundle: dict | None = None) -> dict:
    """Predict price for a single feature dict.

    Returns the point estimate plus an interval derived from the model's
    held-out relative-error quantiles, and a rough confidence label.
    """
    bundle = bundle or load_bundle()
    row = {k: features.get(k) for k in ROW_FIELDS}
    row["fuel"] = row["fuel"] or "Petrol"
    row["transmission"] = row["transmission"] or "Manual"
    row["mileage_km"] = row["mileage_km"] or 0
    row["is_imported_model"] = row["is_imported_model"] or 0

    pred = float(predict_frame(pd.DataFrame([row]), bundle)[0])

    # Adaptive interval: p10/p90 of held-out relative error for the band the
    # *predicted* price falls in (cheap cars are proportionally noisier than
    # mid-range ones). Falls back to the global interval when a band is absent.
    iv = bundle.get("interval") or {"rel_p10": -0.25, "rel_p90": 0.25}
    by_band = bundle.get("interval_by_band") or {}
    iv = by_band.get(str(band_index(pred)), iv)
    low = max(pred * (1 + iv["rel_p10"]), 1.0)
    high = pred * (1 + iv["rel_p90"])

    # Confidence from the *width* of the calibrated band interval.
    width = (high - low) / pred
    confidence = "high" if width <= 0.24 else "medium" if width <= 0.36 else "low"

    return {
        "predicted_price": round(pred, -3),
        "low": round(low, -3),
        "high": round(high, -3),
        "confidence": confidence,
        "model_mae": round(bundle["metrics"]["holdout"]["mae"], -3),
        "median_ape": round(bundle["metrics"]["holdout"]["median_ape"], 4),
    }


def predict_many(rows: list[dict]) -> list[dict]:
    bundle = load_bundle()
    return [predict_one(r, bundle) for r in rows]


def _main() -> None:
    import json, sys
    payload = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {
        "make": "Toyota", "model": "Corolla", "variant": "GLi 1.3 VVTi",
        "year": 2018, "mileage_km": 69000, "engine_cc": 1300, "fuel": "Petrol",
        "transmission": "Automatic", "city": "Islamabad",
    }
    print(json.dumps(predict_one(payload), indent=2))


if __name__ == "__main__":
    _main()
