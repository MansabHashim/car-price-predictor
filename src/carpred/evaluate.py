"""Where is the model trustworthy? Error breakdowns by brand, price band, city.

    python -m carpred.evaluate            # prints a report, writes models/report.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .features import build_vocab, make_matrix
from .predict import load_bundle

PRICE_BANDS = [
    (0, 1_500_000, "under 15 lac"),
    (1_500_000, 3_000_000, "15-30 lac"),
    (3_000_000, 6_000_000, "30-60 lac"),
    (6_000_000, 15_000_000, "60 lac - 1.5 cr"),
    (15_000_000, np.inf, "above 1.5 cr"),
]


def _slice_report(y_true, y_pred, name) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ape = np.abs(y_true - y_pred) / y_true
    return {
        "group": name,
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "median_ape": float(np.median(ape)),
        "within_20pct": float(np.mean(ape <= 0.20)),
    }


def evaluate() -> dict:
    bundle = load_bundle()
    df = pd.read_csv(config.DATASET_CSV)
    if config.HOLDOUT_PATH.exists():
        # Out-of-fold holdout predictions saved by train() (never in-sample).
        test = pd.read_parquet(config.HOLDOUT_PATH)
        pred = test.pop("pred").to_numpy(float)
        test = test.reset_index(drop=True)
    else:
        _, test = train_test_split(df, test_size=0.2, random_state=42)
        test = test.reset_index(drop=True)
        train, _ = train_test_split(df, test_size=0.2, random_state=42)
        vocab = build_vocab(train.reset_index(drop=True), min_count=8)
        model = bundle.get("eval_model") or bundle["model"]
        pred = np.clip(np.expm1(model.predict(make_matrix(test, vocab))), 1, None)
    test = test.assign(pred=pred, ape=np.abs(test["price"] - pred) / test["price"])

    overall = _slice_report(test["price"], pred, "ALL")

    by_make = sorted(
        (_slice_report(g["price"], g["pred"], m)
         for m, g in test.groupby("make") if len(g) >= 25),
        key=lambda d: -d["n"],
    )[:15]

    bands = []
    for lo, hi, label in PRICE_BANDS:
        g = test[(test["price"] >= lo) & (test["price"] < hi)]
        if len(g):
            bands.append(_slice_report(g["price"], g["pred"], label))

    by_city = sorted(
        (_slice_report(g["price"], g["pred"], c)
         for c, g in test.groupby("city") if len(g) >= 40),
        key=lambda d: -d["n"],
    )[:12]

    report = {"overall": overall, "by_make": by_make,
              "by_price_band": bands, "by_city": by_city}

    print(f"\nOVERALL  n={overall['n']}  MAE PKR {overall['mae']:,.0f}  "
          f"median APE {overall['median_ape']*100:.1f}%  "
          f"±20% {overall['within_20pct']*100:.0f}%")

    print("\n--- by price band ---")
    for r in bands:
        print(f"  {r['group']:16} n={r['n']:>6}  median APE {r['median_ape']*100:5.1f}%  "
              f"±20% {r['within_20pct']*100:4.0f}%")

    print("\n--- by make (top) ---")
    for r in by_make:
        print(f"  {r['group']:16} n={r['n']:>6}  median APE {r['median_ape']*100:5.1f}%  "
              f"±20% {r['within_20pct']*100:4.0f}%")

    print("\n--- by city (top) ---")
    for r in by_city:
        print(f"  {r['group']:16} n={r['n']:>6}  median APE {r['median_ape']*100:5.1f}%  "
              f"±20% {r['within_20pct']*100:4.0f}%")

    (config.MODELS_DIR / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {config.MODELS_DIR / 'report.json'}")
    return report


if __name__ == "__main__":
    evaluate()
