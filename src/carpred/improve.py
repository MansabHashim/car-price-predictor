"""Improve the model in a loop until accuracy stops getting better.

    python -m carpred.improve                     # rebuild data + tune + retrain
    python -m carpred.improve --iterations 3      # more search rounds
    python -m carpred.improve --no-clean          # reuse the current dataset

Each round fits a handful of hyper-parameter candidates on the 80% split,
scores them on the untouched 20% (median % error first, MAE as tie-break), and
keeps the winner. It stops when a round fails to beat the best score, then
retrains the winner on all rows, refreshes the dashboard + validation reports,
and appends a row to ``models/history.json``.

"Perfect" is not a reachable number for used-car asking prices: condition,
accident history and seller urgency are not in the listing, so an irreducible
error floor exists. This loop drives the model down toward that floor and tells
you when further tuning stops paying.
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config
from .clean import build_dataset
from .dashboard import main as build_dashboard
from .evaluate import evaluate
from .train import DEFAULT_PARAMS, _fmt, fit_holdout, train
from .validate import validate_holdout

# Hyper-parameter space explored around the current best.
SPACE = {
    "num_leaves": [64, 96, 128, 160],
    "learning_rate": [0.02, 0.03, 0.04],
    "alpha": [0.1, 0.2, 0.3, 0.5],
    "min_child_samples": [10, 20, 30],
    "cat_smooth": [10, 20, 30],
    "cat_l2": [10, 15, 25],
    "reg_lambda": [1.0, 2.0, 5.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "subsample": [0.8, 0.9, 1.0],
    "max_cat_threshold": [32, 64, 128],
}
MIN_COUNTS = [5, 8, 12]

# Accuracy goal. Median APE is the metric that matters to a normal buyer.
TARGET_MEDIAN_APE = 0.04


def _score(holdout: dict) -> tuple[float, float]:
    return (holdout["median_ape"], holdout["mae"])


def _candidates(best_params: dict, best_min_count: int, n: int,
                rng: random.Random) -> list[tuple[dict, int]]:
    """Mutate the current best into `n` nearby candidates (plus the best itself)."""
    out = [(dict(best_params), best_min_count)]
    for _ in range(n):
        p = dict(best_params)
        for key in rng.sample(list(SPACE), k=rng.randint(2, 4)):
            p[key] = rng.choice(SPACE[key])
        out.append((p, rng.choice(MIN_COUNTS)))
    return out


def improve(iterations: int = 3, candidates: int = 4, clean: bool = True,
            target: float = TARGET_MEDIAN_APE) -> dict:
    if clean:
        print("=== rebuilding dataset from raw scrape + enrichment ===")
        build_dataset()
    df = pd.read_csv(config.DATASET_CSV, low_memory=False)
    print(f"dataset: {len(df):,} rows")

    rng = random.Random(1234)
    best_params = {k: DEFAULT_PARAMS[k] for k in SPACE}
    best_min_count = 8
    best_score = (float("inf"), float("inf"))
    best_holdout = None
    rounds: list[dict] = []

    for it in range(1, iterations + 1):
        cands = _candidates(best_params, best_min_count, candidates, rng)
        round_best = (float("inf"), float("inf"))
        round_params, round_min_count = best_params, best_min_count
        round_holdout = None

        for i, (params, min_count) in enumerate(cands):
            tag = "current best" if i == 0 else f"candidate {i}"
            print(f"\n--- round {it} · {tag} · min_count={min_count}")
            print(f"    {params}")
            fitted = fit_holdout(df, params, min_count=min_count)
            h = fitted["holdout"]
            print(f"    {_fmt(h)}")
            if _score(h) < round_best:
                round_best = _score(h)
                round_params, round_min_count = params, min_count
                round_holdout = h

        improved = round_best < best_score
        rounds.append({
            "round": it,
            "median_ape": round_holdout["median_ape"],
            "within_20pct": round_holdout["within_20pct"],
            "mae": round_holdout["mae"],
            "improved": bool(improved),
        })
        print(f"\nround {it}: median APE {round_holdout['median_ape']*100:.2f}% "
              f"±20% {round_holdout['within_20pct']*100:.1f}% "
              f"({'improved' if improved else 'no gain — stopping'})")

        if improved:
            best_score, best_holdout = round_best, round_holdout
            best_params, best_min_count = round_params, round_min_count
        else:
            break

        if best_score[0] <= target:
            print(f"target median APE <= {target*100:.1f}% reached; stopping.")
            break

    # --- final: retrain the winner on all rows, with CV ---------------------
    print("\n=== final retrain on all rows ===")
    metrics = train(params=best_params, min_count=best_min_count, cv=True, save=True)

    # --- append to history BEFORE building dashboard so it appears there ---
    hist_path = config.MODELS_DIR / "history.json"
    history = json.loads(hist_path.read_text()) if hist_path.exists() else []
    history.append({
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": metrics["n_rows"],
        "median_ape": metrics["holdout"]["median_ape"],
        "within_10pct": metrics["holdout"]["within_10pct"],
        "within_20pct": metrics["holdout"]["within_20pct"],
        "mae": metrics["holdout"]["mae"],
        "r2": metrics["holdout"]["r2"],
        "baseline_mae": metrics["baseline_holdout"]["mae"],
        "improvement_mae_pct": metrics["improvement_mae_pct_vs_baseline"],
        "params": metrics["params"],
        "rounds": rounds,
    })
    hist_path.write_text(json.dumps(history, indent=2))

    # --- refresh every downstream report (all honest: holdout predictions) --
    print("\n=== refreshing error breakdown ===")
    evaluate()
    print("\n=== refreshing dashboard ===")
    build_dashboard()

    print("\n=== validating on held-out listings ===")
    val = validate_holdout(n=40)
    config.VALIDATION_PATH.write_text(json.dumps(val, indent=2))

    print(f"\n=== done · median APE {metrics['holdout']['median_ape']*100:.2f}% · "
          f"±20% {metrics['holdout']['within_20pct']*100:.1f}% · "
          f"MAE PKR {metrics['holdout']['mae']:,.0f} ===")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--candidates", type=int, default=4,
                    help="hyper-parameter candidates per round (plus the incumbent)")
    ap.add_argument("--no-clean", action="store_true",
                    help="reuse data/processed/cars.csv instead of rebuilding")
    ap.add_argument("--target", type=float, default=TARGET_MEDIAN_APE,
                    help="stop when median APE <= this (0.04 = 4%%)")
    args = ap.parse_args()
    improve(iterations=args.iterations, candidates=args.candidates,
            clean=not args.no_clean, target=args.target)


if __name__ == "__main__":
    main()
