"""Shared feature construction for training and inference.

The same function builds the design matrix in both places so a saved model
always sees features computed exactly the way it was trained on.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

CURRENT_YEAR = datetime.now().year
OTHER = "__other__"

CAT_FEATURES = [
    "make", "model", "variant", "city", "fuel", "transmission",
    "body_type", "assembly",
]
NUM_FEATURES = [
    "year", "age", "mileage_km", "mileage_missing", "km_per_year", "engine_cc",
    "is_automatic", "is_imported_model", "engine_cc_missing",
]
# Detail-page fields that cannot be known at serving time. They are derived
# per (make, model) and imputed at inference, so the reported holdout metrics
# are measured in the exact input space the web app uses.
CAT_DEFAULTS = {c: OTHER for c in ["variant", "body_type", "assembly"]}
FEATURES = CAT_FEATURES + NUM_FEATURES
TARGET = "price"

# Price bands (PKR) used for the adaptive prediction interval, calibration and
# dashboard slices. Index 0..4 matches ``np.digitize(price, PRICE_BAND_EDGES)``.
PRICE_BAND_EDGES = [1_500_000, 3_000_000, 6_000_000, 15_000_000]
PRICE_BAND_LABELS = [
    "under 15 lac", "15–30 lac", "30–60 lac", "60 lac – 1.5 cr", "above 1.5 cr",
]


def band_index(price: float) -> int:
    """Band index (0..4) for a predicted price in PKR."""
    return int(np.digitize([float(price)], PRICE_BAND_EDGES)[0])


def band_indices(prices) -> np.ndarray:
    """Vectorised band indices for an array of prices."""
    return np.digitize(np.asarray(prices, dtype=float), PRICE_BAND_EDGES)


def _norm_text(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return OTHER
    s = str(s).strip()
    return s if s else OTHER


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level derived features (no vocabulary needed)."""
    df = df.copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(CURRENT_YEAR - 5)
    df["age"] = (CURRENT_YEAR - df["year"]).clip(lower=0)
    raw_mileage = pd.to_numeric(df["mileage_km"], errors="coerce")
    if "mileage_missing" in df.columns:
        df["mileage_missing"] = (
            pd.to_numeric(df["mileage_missing"], errors="coerce")
            .fillna(raw_mileage.isna().astype(int)).fillna(0).astype(int)
        )
    else:
        df["mileage_missing"] = raw_mileage.isna().astype(int)
    df["mileage_km"] = raw_mileage.fillna(0).clip(lower=0, upper=1_000_000)
    df["km_per_year"] = df["mileage_km"] / df["age"].clip(lower=1)
    df["engine_cc"] = pd.to_numeric(df["engine_cc"], errors="coerce")
    df["engine_cc_missing"] = df["engine_cc"].isna().astype(int)
    df["engine_cc"] = df["engine_cc"].where(df["engine_cc"].between(600, 8000))
    df["is_automatic"] = (
        df.get("transmission", pd.Series(index=df.index)).astype(str).str.lower() == "automatic"
    ).astype(int)
    if "is_imported_model" not in df.columns:
        df["is_imported_model"] = 0
    # Body type / assembly are model-determined in practice; if the caller
    # cannot supply them, fall back to the imported-model signal.
    for col in CAT_FEATURES:
        default = CAT_DEFAULTS.get(col, OTHER)
        if col in df.columns:
            df[col] = df[col].map(_norm_text)
        else:
            df[col] = default
    fallback = df["is_imported_model"].map({1: "Imported", 0: "Local"})
    df["assembly"] = df["assembly"].where(df["assembly"] != OTHER, fallback)
    return df


def build_vocab(df: pd.DataFrame, min_count: int = 8) -> dict[str, list[str]]:
    """Keep categories seen at least ``min_count`` times; everything else -> OTHER."""
    df = base_features(df)
    vocab: dict[str, list[str]] = {}
    for col in CAT_FEATURES:
        counts = df[col].value_counts()
        keep = sorted(counts[counts >= min_count].index.tolist())
        vocab[col] = keep
    return vocab


def apply_vocab(df: pd.DataFrame, vocab: dict[str, list[str]]) -> pd.DataFrame:
    df = df.copy()
    for col in CAT_FEATURES:
        keep = set(vocab.get(col, []))
        df[col] = df[col].where(df[col].isin(keep), OTHER)
    return df


def make_matrix(df: pd.DataFrame, vocab: dict[str, list[str]]) -> pd.DataFrame:
    """Return an X matrix with categorical columns as pandas ``category`` dtype."""
    df = apply_vocab(base_features(df), vocab)
    X = df[FEATURES].copy()
    for col in CAT_FEATURES:
        cats = list(dict.fromkeys(vocab.get(col, []) + [OTHER]))
        X[col] = pd.Categorical(X[col], categories=cats)
    return X
