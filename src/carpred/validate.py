"""Validate the model against real PakWheels asking prices.

Two modes:

    python -m carpred.validate                 # held-out listings (offline)
    python -m carpred.validate --live 3        # fresh live search pages

Held-out mode compares predictions with the asking price of listings the model
never saw in training. Live mode fetches current PakWheels search pages, parses
them, predicts, and compares — a true out-of-sample check against the live
market. Writes ``models/validation.json``.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone

import httpx
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .clean import IMPORTED_MODELS, load_raw
from .features import build_vocab, make_matrix
from .predict import load_bundle, predict_frame


def _status(ape: float) -> str:
    if ape <= 0.10:
        return "match"
    if ape <= 0.20:
        return "close"
    return "miss"


def _rows(frame: pd.DataFrame, pred: np.ndarray, actual: np.ndarray,
          bundle: dict, source: str, limit: int) -> list[dict]:
    iv = bundle.get("interval") or {"rel_p10": -0.25, "rel_p90": 0.25}
    out = []
    for i in range(min(limit, len(frame))):
        a = float(actual[i])
        p = float(pred[i])
        ape = abs(a - p) / max(a, 1)
        out.append({
            "source": source,
            "url": frame.iloc[i].get("url"),
            "make": frame.iloc[i].get("make"),
            "model": frame.iloc[i].get("model"),
            "variant": frame.iloc[i].get("variant"),
            "year": int(frame.iloc[i].get("year") or 0),
            "city": frame.iloc[i].get("city"),
            "actual": int(round(a)),
            "predicted": int(round(p)),
            "low": int(round(p * (1 + iv["rel_p10"]))),
            "high": int(round(p * (1 + iv["rel_p90"]))),
            "diff_pct": round((p / a - 1) * 100, 1),
            "ape": round(ape, 4),
            "status": _status(ape),
        })
    return out


def _summary(apes: list[float], actual: np.ndarray, pred: np.ndarray) -> dict:
    apes = np.asarray(apes, float)
    return {
        "n": int(len(apes)),
        "mae": float(np.mean(np.abs(np.asarray(actual) - np.asarray(pred)))),
        "median_ape": float(np.median(apes)),
        "within_10pct": float(np.mean(apes <= 0.10)),
        "within_20pct": float(np.mean(apes <= 0.20)),
        "match": int(np.sum(apes <= 0.10)),
        "close": int(np.sum((apes > 0.10) & (apes <= 0.20))),
        "miss": int(np.sum(apes > 0.20)),
    }


def validate_holdout(n: int = 40) -> dict:
    bundle = load_bundle()
    test = pd.read_parquet(config.HOLDOUT_PATH)
    pred = test.pop("pred").to_numpy(float)
    test = test.reset_index(drop=True)
    actual = test["price"].to_numpy(float)
    ape = np.abs(actual - pred) / np.clip(actual, 1, None)

    rng = np.random.default_rng(7)
    pick = rng.choice(len(test), size=min(n, len(test)), replace=False)
    sample = test.iloc[pick].reset_index(drop=True)
    rows = _rows(sample, pred[pick], actual[pick], bundle, "holdout", n)
    rows.sort(key=lambda r: r["ape"])
    return {
        "source": "holdout",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": _summary(ape.tolist(), actual, pred),
        "rows": rows,
    }


def validate_live(n_pages: int = 3, per_page: int = 35) -> dict:
    """Fetch fresh search pages and compare predictions to their asking prices."""
    try:
        from .parse import parse_search_page
    except ImportError as exc:  # optional 'crawler' extra
        raise RuntimeError(
            "Live validation needs the optional crawler dependencies "
            "(install selectolax: pip install 'carpred[crawler]')."
        ) from exc
    bundle = load_bundle()
    records: list[dict] = []
    seen: set[int] = set()
    headers = {"User-Agent": random.choice(config.USER_AGENTS)}
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for page in range(1, n_pages + 1):
            url = f"{config.BASE_SEARCH_URL}?page={page}"
            try:
                r = client.get(url, headers=headers)
            except httpx.HTTPError as e:
                raise RuntimeError(f"network error fetching page {page}: {e}")
            if r.status_code != 200:
                raise RuntimeError(f"PakWheels returned HTTP {r.status_code} on page {page}")
            recs = parse_search_page(r.text)
            for rec in recs:
                if rec["ad_id"] in seen:
                    continue
                seen.add(rec["ad_id"])
                records.append(rec)
            time.sleep(1.0)

    df = pd.DataFrame(records)
    df = df.dropna(subset=["price", "make", "model", "year"])
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df.dropna(subset=["year"]).reset_index(drop=True)
    df["mileage_km"] = pd.to_numeric(df["mileage_km"], errors="coerce")
    df["engine_cc"] = pd.to_numeric(df["engine_cc"], errors="coerce")
    df["fuel"] = df["fuel"].fillna("Unknown")
    df["transmission"] = df["transmission"].fillna("Unknown")
    df["is_imported_model"] = df["model"].fillna("").str.lower().apply(
        lambda m: int(any(k in m for k in IMPORTED_MODELS))
    )

    pred = predict_frame(df, bundle)
    actual = df["price"].to_numpy(float)
    ape = np.abs(actual - pred) / np.clip(actual, 1, None)

    rng = np.random.default_rng()
    pick = rng.choice(len(df), size=min(per_page, len(df)), replace=False)
    sample = df.iloc[pick].reset_index(drop=True)
    rows = _rows(sample, pred[pick], actual[pick], bundle, "live", per_page)
    rows.sort(key=lambda r: r["ape"])
    return {
        "source": "live",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pages": n_pages,
        "summary": _summary(ape.tolist(), actual, pred),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", type=int, default=0,
                    help="fetch N fresh PakWheels search pages instead of holdout")
    ap.add_argument("--rows", type=int, default=40)
    args = ap.parse_args()

    result = validate_live(args.live) if args.live else validate_holdout(args.rows)
    if result["source"] == "live":
        path = config.VALIDATION_LIVE_PATH
    else:
        path = config.VALIDATION_PATH
    path.write_text(json.dumps(result, indent=2))

    s = result["summary"]
    print(f"\n[{result['source']}] n={s['n']}  median APE {s['median_ape']*100:.1f}%  "
          f"±10% {s['within_10pct']*100:.0f}%  ±20% {s['within_20pct']*100:.0f}%")
    print(f" match {s['match']}  close {s['close']}  miss {s['miss']}")
    for row in result["rows"][:10]:
        print(f"  {row['year']} {row['make']} {row['model']:<18} "
              f"actual {row['actual']:>10,}  pred {row['predicted']:>10,}  "
              f"{row['diff_pct']:+.1f}%  {row['status']}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
