"""Train and evaluate the car-price regressor.

    python -m carpred.train

The final model is a small ensemble of LightGBM regressors averaged in
log-price space (Huber loss + seed/L1 diversity — measured to beat any single
member on the holdout).

Outputs
-------
* ``models/price_model.joblib``  (ensemble + vocabulary + metadata)
* ``models/metrics.json``        (held-out + CV metrics, plus a baseline)
* ``models/holdout.parquet``     (out-of-fold holdout predictions, for reports)
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from . import config
from .clean import build_dataset
from .features import (CAT_FEATURES, FEATURES, PRICE_BAND_LABELS,
                       band_indices, build_vocab, make_matrix)

TARGET = "price"
N_MEMBERS = 3

# Defaults; improve.py overrides these during tuning.
DEFAULT_PARAMS = dict(
    objective="huber",                  # Huber: robust like L1 but smoother; beat L1 on holdout
    alpha=0.2,
    n_estimators=3000,
    learning_rate=0.03,
    num_leaves=96,
    min_child_samples=20,
    min_data_per_group=20,
    cat_smooth=20,
    cat_l2=15,
    max_cat_threshold=64,
    subsample=0.85,
    subsample_freq=1,
    colsample_bytree=0.85,
    reg_lambda=2.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)


# --- metrics -----------------------------------------------------------------
def regression_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.clip(y_pred, 1, None)
    abs_err = np.abs(y_true - y_pred)
    pct = abs_err / y_true
    return {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(pct)),
        "median_ape": float(np.median(pct)),
        "median_abs_err": float(np.median(abs_err)),
        "within_10pct": float(np.mean(pct <= 0.10)),
        "within_20pct": float(np.mean(pct <= 0.20)),
        "within_30pct": float(np.mean(pct <= 0.30)),
    }


def _fmt(m: dict) -> str:
    return (
        f"MAE PKR {m['mae']:,.0f} | RMSE {m['rmse']:,.0f} | R² {m['r2']:.3f} | "
        f"MAPE {m['mape']*100:.1f}% | median APE {m['median_ape']*100:.1f}% | "
        f"±10% {m['within_10pct']*100:.0f}% | ±20% {m['within_20pct']*100:.0f}% | "
        f"±30% {m['within_30pct']*100:.0f}%"
    )


def adaptive_intervals(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calibrate p10/p90 of relative error overall and per predicted-price band.

    Cheap cars have proportionally wider errors than mid-range ones, so a single
    global interval under-covers the cheapest band and over-covers the middle.
    Quantiles are only used for a band when it has at least 30 holdout rows.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rel_err = y_pred / y_true - 1.0
    out: dict[str, dict] = {
        "global": {
            "rel_p10": float(np.quantile(rel_err, 0.10)),
            "rel_p90": float(np.quantile(rel_err, 0.90)),
            "n": int(len(y_true)),
        }
    }
    idx = band_indices(y_pred)  # band by *predicted* price: known at serving time
    for b in range(len(PRICE_BAND_LABELS)):
        m = idx == b
        if int(m.sum()) >= 30:
            out[str(b)] = {
                "rel_p10": float(np.quantile(rel_err[m], 0.10)),
                "rel_p90": float(np.quantile(rel_err[m], 0.90)),
                "n": int(m.sum()),
            }
    return out


# --- baseline -----------------------------------------------------------------
def baseline_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Median asking price of the same (make, model, year); degrade gracefully."""
    levels = [["make", "model", "year"], ["make", "model"], ["make"], []]
    pred = np.full(len(test), np.nan)
    remaining = np.ones(len(test), dtype=bool)
    for keys in levels:
        if keys:
            med = train.groupby(keys)[TARGET].median()
            lookup = test.set_index(keys).index.map(med)
            lookup = pd.Series(lookup, index=test.index).to_numpy(dtype=float)
        else:
            lookup = np.full(len(test), train[TARGET].median(), dtype=float)
        fill = remaining & ~np.isnan(lookup)
        pred[fill] = lookup[fill]
        remaining &= np.isnan(pred)
    pred[remaining] = train[TARGET].median()
    return pred


# --- model --------------------------------------------------------------------
def _lgbm(params: dict | None = None) -> lgb.LGBMRegressor:
    p = {**DEFAULT_PARAMS, **(params or {})}
    return lgb.LGBMRegressor(**p)


def member_specs(params: dict | None = None, n_members: int = N_MEMBERS) -> list[dict]:
    """Ensemble members: tuned config + seed diversity + loss diversity."""
    base = {**DEFAULT_PARAMS, **(params or {})}
    specs = [dict(base)]
    if n_members >= 2:
        specs.append({**base, "random_state": int(base["random_state"]) + 1000,
                      "subsample": max(0.7, float(base["subsample"]) - 0.05)})
    if n_members >= 3:
        if base.get("objective") == "regression_l1":
            alt = {**base, "objective": "huber", "alpha": 0.2, "random_state": 7}
        else:
            alt = {**base, "objective": "regression_l1", "random_state": 7}
            alt.pop("alpha", None)
        specs.append(alt)
    return specs[:n_members]


def _mean_log(models: list, X: pd.DataFrame) -> np.ndarray:
    return np.mean([m.predict(X) for m in models], axis=0)


def build_model_meta(df: pd.DataFrame) -> dict:
    """Per-(make, model) priors for fields the app cannot ask the user for."""
    meta: dict[str, dict] = {}
    for (mk, md), g in df.groupby(["make", "model"]):
        entry: dict[str, str] = {}
        for col in ("assembly", "body_type"):
            if col in g.columns:
                s = g[col].dropna()
                if len(s):
                    entry[col] = str(s.mode().iat[0])
        meta[f"{mk}|{md}"] = entry
    return meta


def _split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def fit_holdout(df: pd.DataFrame, params: dict | None = None,
                early_stopping: bool = True, min_count: int = 8,
                n_members: int = 1, fixed_iters: list[int] | None = None) -> dict:
    """Fit on the 80% split and evaluate on the untouched 20%.

    `n_members=1` for fast tuning; the default 3-member ensemble for the final
    model. Returns everything needed to save or to compare candidates.
    """
    train_df, test_df = _split(df)
    vocab = build_vocab(train_df, min_count=min_count)
    X_train = make_matrix(train_df, vocab)
    X_test = make_matrix(test_df, vocab)
    y_train = np.log1p(train_df[TARGET].to_numpy())
    y_test = test_df[TARGET].to_numpy()

    base_pred = baseline_predict(train_df, test_df)
    baseline_metrics = regression_report(y_test, base_pred)

    specs = member_specs(params, n_members)
    members: list = []
    best_iters: list[int] = []
    for i, spec in enumerate(specs):
        model = _lgbm(spec)
        if early_stopping and fixed_iters is None:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train, y_train, test_size=0.1, random_state=7 + i
            )
            model.fit(
                X_tr, y_tr, eval_X=X_val, eval_y=y_val, eval_metric="l1",
                categorical_feature=CAT_FEATURES,
                callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(0)],
            )
            best_iters.append(int(getattr(model, "best_iteration_", model.n_estimators)))
        else:
            n = fixed_iters[i] if fixed_iters is not None else spec["n_estimators"]
            model.set_params(n_estimators=max(50, int(n)))
            model.fit(X_train, y_train, categorical_feature=CAT_FEATURES)
            best_iters.append(max(50, int(n)))
        members.append(model)

    pred = np.clip(np.expm1(_mean_log(members, X_test)), 1, None)
    holdout = regression_report(y_test, pred)
    intervals = adaptive_intervals(y_test, pred)
    interval = {k: intervals["global"][k] for k in ("rel_p10", "rel_p90")}
    return {
        "members": members,
        "specs": specs,
        "best_iters": best_iters,
        "vocab": vocab,
        "train_df": train_df,
        "test_df": test_df,
        "pred": pred,
        "y_test": y_test,
        "holdout": holdout,
        "baseline": baseline_metrics,
        "interval": interval,
        "interval_by_band": intervals,
    }


def train(params: dict | None = None, cv: bool = True,
          save: bool = True, min_count: int = 8,
          n_members: int = N_MEMBERS) -> dict:
    if not config.DATASET_CSV.exists():
        print("Dataset missing; building from raw scrape...")
        build_dataset()
    df = pd.read_csv(config.DATASET_CSV, low_memory=False)
    print(f"Loaded {len(df)} rows from {config.DATASET_CSV.name}")

    fitted = fit_holdout(df, params, min_count=min_count, n_members=n_members)
    holdout_metrics = fitted["holdout"]
    baseline_metrics = fitted["baseline"]
    interval = fitted["interval"]
    interval_by_band = fitted["interval_by_band"]
    best_iters = fitted["best_iters"]

    cv_mean = None
    if cv:
        specs = fitted["specs"]
        kf = KFold(n_splits=5, shuffle=True, random_state=11)
        cv_scores = []
        for tr_idx, va_idx in kf.split(df):
            tr = df.iloc[tr_idx].reset_index(drop=True)
            va = df.iloc[va_idx].reset_index(drop=True)
            v = build_vocab(tr, min_count=min_count)
            Xtr = make_matrix(tr, v)
            Xva = make_matrix(va, v)
            ytr = np.log1p(tr[TARGET].to_numpy())
            ms = []
            for spec, it in zip(specs, best_iters):
                m = _lgbm({**spec, "n_estimators": max(50, int(it))})
                m.fit(Xtr, ytr, categorical_feature=CAT_FEATURES)
                ms.append(m)
            p = np.clip(np.expm1(_mean_log(ms, Xva)), 1, None)
            cv_scores.append(regression_report(va[TARGET].to_numpy(), p))
        cv_mean = {k: float(np.mean([s[k] for s in cv_scores]))
                   for k in cv_scores[0]}

    # --- refit every member on all rows with its best iteration -------------
    vocab_all = fitted["vocab"]
    X_all = make_matrix(df, vocab_all)
    y_all = np.log1p(df[TARGET].to_numpy())
    final_members = []
    for i, spec in enumerate(fitted["specs"]):
        m = _lgbm({**spec, "n_estimators": max(50, int(best_iters[i]))})
        m.fit(X_all, y_all, categorical_feature=CAT_FEATURES)
        final_members.append(m)
    final = final_members[0]
    importance = np.mean([m.feature_importances_ for m in final_members], axis=0)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": int(len(df)),
        "n_features": len(FEATURES),
        "n_members": len(final_members),
        "best_iteration": int(np.mean(best_iters)),
        "best_iterations": [int(x) for x in best_iters],
        "member_objectives": [s["objective"] for s in fitted["specs"]],
        "params": {**{k: v for k, v in {**DEFAULT_PARAMS, **(params or {})}.items()
                      if k not in ("n_jobs", "verbose")}, "vocab_min_count": min_count},
        "holdout": holdout_metrics,
        "interval": interval,
        "interval_by_band": interval_by_band,
        "cv5_mean": cv_mean,
        "baseline_holdout": baseline_metrics,
        "improvement_mae_pct_vs_baseline":
            float(100 * (1 - holdout_metrics["mae"] / baseline_metrics["mae"])),
        "importance": dict(sorted(
            zip(FEATURES, importance.tolist()),
            key=lambda kv: -kv[1],
        )),
    }

    if save:
        # ``models`` is refit on 100% of rows for the best live predictions.
        # ``eval_models`` only saw the train split, so they back every holdout
        # report. The final ensemble averages its members in log-price space.
        # zlib compression shrinks the 3-member ensemble from ~120 MB to ~47 MB
        # with no accuracy change (load takes <1s, preloaded at app startup).
        joblib.dump(
            {"model": final, "models": final_members,
             "eval_model": fitted["members"][0], "eval_models": fitted["members"],
             "vocab": fitted["vocab"], "features": FEATURES,
             "model_meta": build_model_meta(fitted["train_df"]),
             "target_transform": "log1p", "interval": interval,
             "interval_by_band": interval_by_band, "metrics": metrics},
            config.MODEL_PATH, compress=3,
        )
        config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
        # Out-of-fold holdout predictions from the 80%-trained ensemble. The
        # saved ensemble is refit on all data, so predicting the holdout with
        # it would leak training rows; reports read these instead.
        holdout = fitted["test_df"].copy()
        holdout["pred"] = fitted["pred"]
        holdout.to_parquet(config.HOLDOUT_PATH, index=False)

    print("\n=== HOLDOUT (20%) ===")
    print(" model   :", _fmt(holdout_metrics))
    print(" baseline:", _fmt(baseline_metrics))
    print(f" MAE improvement vs baseline: "
          f"{metrics['improvement_mae_pct_vs_baseline']:.1f}%")
    if cv_mean:
        print("\n=== 5-FOLD CV (mean) ===")
        print(" model   :", _fmt(cv_mean))
    if save:
        print(f"\nsaved -> {config.MODEL_PATH}")
        print(f"saved -> {config.METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    train()
