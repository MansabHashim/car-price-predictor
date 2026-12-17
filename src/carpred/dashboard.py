"""Build the dashboard dataset: how well does the model actually perform?

    python -m carpred.dashboard          # -> models/dashboard.json

Everything here is measured on the *held-out* 20% split (the same split the
trainer used), so the numbers are honest: these cars were never seen while
training. The JSON feeds the /dashboard page in the web app.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .features import build_vocab, make_matrix
from .predict import load_bundle

PRICE_BANDS = [
    (0, 1_500_000, "under 15 lac"),
    (1_500_000, 3_000_000, "15–30 lac"),
    (3_000_000, 6_000_000, "30–60 lac"),
    (6_000_000, 15_000_000, "60 lac – 1.5 cr"),
    (15_000_000, np.inf, "above 1.5 cr"),
]

APE_BINS = [0, 2.5, 5, 7.5, 10, 15, 20, 30, 40, 50, 75, 100, np.inf]
APE_LABELS = ["0–2.5", "2.5–5", "5–7.5", "7.5–10", "10–15", "15–20",
              "20–30", "30–40", "40–50", "50–75", "75–100", "100+"]


def _slice(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ape = np.abs(y_true - y_pred) / np.clip(y_true, 1, None)
    return {
        "group": name,
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "median_ape": float(np.median(ape)),
        "within_10pct": float(np.mean(ape <= 0.10)),
        "within_20pct": float(np.mean(ape <= 0.20)),
        "median_actual": float(np.median(y_true)),
        "median_pred": float(np.median(y_pred)),
    }


def _holdout_frame() -> tuple[pd.DataFrame, np.ndarray]:
    """The exact 20% holdout used by train(), with out-of-fold predictions.

    Uses the predictions saved by train() from the 80%-trained model — the
    saved bundle is refit on all rows, so predicting the holdout with it would
    be in-sample and overstate accuracy.
    """
    hold = pd.read_parquet(config.HOLDOUT_PATH)
    pred = hold.pop("pred").to_numpy(float)
    return hold, pred


def build_dashboard() -> dict:
    metrics = json.loads(config.METRICS_PATH.read_text())
    test, pred = _holdout_frame()
    y = test["price"].to_numpy(float)
    ape = np.abs(y - pred) / y

    # --- scatter (log-friendly sample, evenly spread over price) ----------
    order = np.argsort(y)
    idx = order[np.linspace(0, len(order) - 1, min(1600, len(order))).astype(int)]
    scatter = [
        {"a": int(round(y[i])), "p": int(round(pred[i]))}
        for i in idx
    ]

    # --- error deep-dive: worst misses with links back to the listing ----
    def _band(price: float) -> str:
        for lo, hi, label in PRICE_BANDS:
            if lo <= price < hi:
                return label
        return PRICE_BANDS[-1][2]

    worst_order = np.argsort(-ape)[:50]
    worst_misses = []
    for i in worst_order:
        row = test.iloc[int(i)]
        a = float(row["price"])
        p = float(pred[int(i)])
        worst_misses.append({
            "make": str(row.get("make") or ""),
            "model": str(row.get("model") or ""),
            "variant": None if pd.isna(row.get("variant")) else str(row.get("variant")),
            "year": int(row.get("year") or 0),
            "city": None if pd.isna(row.get("city")) else str(row.get("city")),
            "actual": int(round(a)),
            "predicted": int(round(p)),
            "ape": round(float(ape[int(i)]), 4),
            "diff_pct": round((p / a - 1) * 100, 1),
            "band": _band(a),
            "url": None if pd.isna(row.get("url")) else str(row.get("url")),
        })
    error_summary = {
        "n_total": int(len(test)),
        "n_miss": int(np.sum(ape > 0.20)),
        "n_close": int(np.sum((ape > 0.10) & (ape <= 0.20))),
        "n_match": int(np.sum(ape <= 0.10)),
        "n_shown": len(worst_misses),
    }

    # --- APE histogram -----------------------------------------------------
    counts, _ = np.histogram(ape * 100, bins=APE_BINS)
    ape_hist = {"labels": APE_LABELS, "counts": counts.tolist()}

    # --- signed error histogram (predicted vs actual) ----------------------
    signed = (pred / y - 1) * 100
    s_bins = [-100, -50, -40, -30, -20, -10, -5, 0, 5, 10, 20, 30, 40, 50, 100]
    s_counts, _ = np.histogram(np.clip(signed, -100, 100), bins=s_bins)
    s_labels = [f"{s_bins[i]}..{s_bins[i+1]}" for i in range(len(s_bins) - 1)]
    signed_hist = {"labels": s_labels, "counts": s_counts.tolist()}

    # --- breakdowns --------------------------------------------------------
    bands = []
    for lo, hi, label in PRICE_BANDS:
        m = (test["price"] >= lo) & (test["price"] < hi)
        if m.any():
            bands.append(_slice(y[m], pred[m], label))

    by_make = sorted(
        (_slice(g["price"], pred[g.index], mk)
         for mk, g in test.groupby("make") if len(g) >= 25),
        key=lambda d: -d["n"],
    )[:15]

    by_city = sorted(
        (_slice(g["price"], pred[g.index], c)
         for c, g in test.groupby("city") if len(g) >= 40),
        key=lambda d: -d["n"],
    )[:12]

    by_year = sorted(
        (_slice(g["price"], pred[g.index], str(int(yr)))
         for yr, g in test.groupby("year") if len(g) >= 25),
        key=lambda d: d["group"],
    )

    # --- calibration: median predicted vs median actual per band ----------
    calibration = [
        {"band": b["group"], "actual": b["median_actual"], "pred": b["median_pred"]}
        for b in bands
    ]

    # --- enrichment coverage ----------------------------------------------
    coverage = {}
    for col in ("assembly", "body_type", "color", "registered_in", "feature_count"):
        if col in test.columns:
            coverage[col] = float(test[col].notna().mean())

    # --- model history (each improve.py run appends a row) -----------------
    hist_path = config.MODELS_DIR / "history.json"
    history = json.loads(hist_path.read_text()) if hist_path.exists() else []

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": metrics,
        "n_test": int(len(test)),
        "scatter": scatter,
        "ape_hist": ape_hist,
        "signed_hist": signed_hist,
        "by_band": bands,
        "by_make": by_make,
        "by_city": by_city,
        "by_year": by_year,
        "calibration": calibration,
        "coverage": coverage,
        "history": history[-12:],
        "error_summary": error_summary,
        "worst_misses": worst_misses,
    }


def main() -> None:
    data = build_dashboard()
    path = config.MODELS_DIR / "dashboard.json"
    path.write_text(json.dumps(data))
    print(f"wrote {path}  ({len(data['scatter'])} scatter points, "
          f"{data['n_test']} holdout rows)")


if __name__ == "__main__":
    main()
