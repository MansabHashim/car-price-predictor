"""Index of crawled PakWheels listings, so a prediction can be checked against
the actual cars on the market at that price.

The calculator shows the ten most relevant listings whose asking price sits in
the model's predicted range, plus a count of how deep that range is. Direct
comparables (same make and model) are mixed in first, then the nearest-priced
cars of any make, so the block answers both "is this estimate right for my car"
and "what else can I buy for this money".

The full ``cars.csv`` is 23 MB and is not shipped to the server, so the serving
columns are baked into a small parquet index:

    python -m carpred.listings        # -> models/listings.parquet + meta json
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config

# Only what the UI renders; the raw scrape has 50+ columns.
COLUMNS = [
    "url", "make", "model", "variant", "year", "city", "price",
    "mileage_km", "engine_cc", "fuel", "transmission", "body_type",
]

# How many same-make-and-model comps to show before filling with other cars.
SAME_MODEL_CAP = 6


def _snapshot_time() -> str | None:
    """When the crawl behind this dataset ran (raw DB keeps ``scraped_at``)."""
    if not config.RAW_LISTINGS_DB.exists():
        return None
    try:
        with sqlite3.connect(f"file:{config.RAW_LISTINGS_DB}?mode=ro", uri=True) as con:
            row = con.execute("SELECT MAX(scraped_at) FROM listings").fetchone()
    except sqlite3.Error:
        return None
    return str(row[0]) if row and row[0] else None


def build_listings_index(df: pd.DataFrame | None = None) -> dict:
    """Write ``models/listings.parquet`` and return the metadata written."""
    if df is None:
        df = pd.read_csv(config.DATASET_CSV, usecols=COLUMNS, low_memory=False)

    df = df.loc[:, [c for c in COLUMNS if c in df.columns]].copy()
    df = df[df["price"].notna() & (df["price"] > 0) & df["url"].notna()]
    df = df.drop_duplicates("url")
    df["price"] = df["price"].astype("float64")
    df = df.sort_values("price").reset_index(drop=True)

    df.to_parquet(config.LISTINGS_PATH, compression="zstd", index=False)

    meta = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "snapshot_at": _snapshot_time(),
        "n_rows": int(len(df)),
        "source": "PakWheels",
        "price_min": int(df["price"].min()),
        "price_max": int(df["price"].max()),
    }
    config.LISTINGS_META_PATH.write_text(json.dumps(meta, indent=2))
    return meta


@lru_cache(maxsize=1)
def load_listings() -> pd.DataFrame:
    if not config.LISTINGS_PATH.exists():
        raise FileNotFoundError(
            f"No listings index at {config.LISTINGS_PATH}. "
            "Run `python -m carpred.listings` first."
        )
    return pd.read_parquet(config.LISTINGS_PATH)


@lru_cache(maxsize=1)
def load_listings_meta() -> dict:
    if config.LISTINGS_META_PATH.exists():
        return json.loads(config.LISTINGS_META_PATH.read_text())
    return {}


def _native(value, kind):
    """NaN / numpy scalars are not JSON-safe; normalise them."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if pd.isna(value):
        return None
    return kind(value)


def find_comparables(
    df: pd.DataFrame | None,
    predicted: float,
    low: float,
    high: float,
    *,
    make: str | None = None,
    model: str | None = None,
    year: int | None = None,
    city: str | None = None,
    limit: int = 10,
    meta: dict | None = None,
) -> dict:
    """Top ``limit`` real listings for a predicted range.

    Everything priced inside ``[low, high]`` is a candidate; when the range is
    thinner than ``limit`` the nearest-priced cars outside it top the list up
    and are flagged ``in_range: False`` so the UI can say so.
    """
    meta = meta if meta is not None else load_listings_meta()
    empty = {
        "summary": {
            "count_in_range": 0,
            "median_in_range": None,
            "same_model_in_range": 0,
            "total_indexed": 0,
            "snapshot_at": meta.get("snapshot_at"),
            "source": meta.get("source", "PakWheels"),
        },
        "rows": [],
    }
    if df is None or len(df) == 0:
        return empty

    if low > high:
        low, high = high, low

    price = df["price"].to_numpy(dtype="float64")
    year_arr = df["year"].to_numpy(dtype="float64")
    in_range = (price >= low) & (price <= high)

    same_model = (
        ((df["make"] == make) & (df["model"] == model)).to_numpy()
        if make and model else np.zeros(len(df), dtype=bool)
    )
    same_make = (df["make"] == make).to_numpy() if make else np.zeros(len(df), dtype=bool)
    same_city = (df["city"] == city).to_numpy() if city else np.zeros(len(df), dtype=bool)

    # Candidate pool: everything in range, topped up by nearest price if thin.
    pool = np.flatnonzero(in_range)
    if len(pool) < limit:
        outside = np.flatnonzero(~in_range)
        nearest = outside[np.argsort(np.abs(price[outside] - predicted))]
        pool = np.concatenate([pool, nearest[: limit - len(pool)]])
    if len(pool) == 0:
        return empty

    rel = np.abs(price[pool] - predicted) / max(predicted, 1.0)
    tier = np.where(same_model[pool], 0, np.where(same_make[pool], 1, 2))
    # Whatever sits inside the predicted range always outranks a top-up car.
    tier = tier + np.where(in_range[pool], 0, 3)
    year_gap = np.abs(year_arr[pool] - year) if year else np.zeros(len(pool))
    # Relevance, then closeness to the estimate; same-city is a light tiebreak.
    score = rel + np.minimum(year_gap, 20) * 0.004 - same_city[pool] * 0.02
    ordered = pool[np.lexsort((score, tier))]

    # Direct comps = same model inside the range, capped so the rest of the
    # block answers "what else does this money buy"; then everything else in
    # the sorted order (in-range first).
    direct = ordered[same_model[ordered] & in_range[ordered]]
    if len(direct):
        head = direct[:SAME_MODEL_CAP].tolist()
        others = ordered[~(same_model[ordered] & in_range[ordered])].tolist()
        chosen = head + others[: max(0, limit - len(head))]
        if len(chosen) < limit:
            taken = set(chosen)
            chosen += [i for i in ordered.tolist() if i not in taken][: limit - len(chosen)]
    else:
        chosen = ordered[:limit].tolist()
    chosen = chosen[:limit]

    rows = []
    for i in chosen:
        p = float(price[i])
        rows.append({
            "url": df["url"].iat[i],
            "make": df["make"].iat[i],
            "model": df["model"].iat[i],
            "variant": _native(df["variant"].iat[i], str),
            "year": _native(df["year"].iat[i], int),
            "city": _native(df["city"].iat[i], str),
            "price": int(round(p)),
            "mileage_km": _native(df["mileage_km"].iat[i], int),
            "engine_cc": _native(df["engine_cc"].iat[i], int),
            "fuel": _native(df["fuel"].iat[i], str),
            "transmission": _native(df["transmission"].iat[i], str),
            "in_range": bool(low <= p <= high),
            "match": "same model" if same_model[i] else ("same make" if same_make[i] else "other make"),
            "diff_pct": round((p - predicted) / max(predicted, 1.0) * 100, 1),
        })

    in_range_prices = price[in_range]
    summary = {
        "count_in_range": int(in_range.sum()),
        "median_in_range": int(round(float(np.median(in_range_prices)))) if in_range.any() else None,
        "same_model_in_range": int((in_range & same_model).sum()),
        "total_indexed": int(len(df)),
        "snapshot_at": meta.get("snapshot_at"),
        "source": meta.get("source", "PakWheels"),
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    meta = build_listings_index()
    size = config.LISTINGS_PATH.stat().st_size / 1024
    print(f"wrote {config.LISTINGS_PATH} ({size:.0f} KB, {meta['n_rows']:,} listings, "
          f"snapshot {meta['snapshot_at']})")


if __name__ == "__main__":
    main()
