"""Precompute the option lists served by ``GET /api/options``.

    python -m carpred.options          # -> models/options.json

Building these lists scans the 27 MB ``cars.csv`` on every request in the
original app. Precomputing them once keeps request latency low and lets the
Docker image / Railway service start without shipping the dataset.
"""
from __future__ import annotations

import json

import pandas as pd

from . import config


def build_options(df: pd.DataFrame | None = None) -> dict:
    if df is None:
        df = pd.read_csv(config.DATASET_CSV, low_memory=False)
    made = df["make"].value_counts()
    makes = [m for m in made[made >= 20].index]
    makes = ["Other"] + makes

    models_by_make: dict[str, list[str]] = {}
    variants_by_model: dict[str, list[str]] = {}
    for make in makes:
        sub = df[df["make"] == make]["model"].value_counts()
        keep = [m for m in sub[sub >= 5].index][:120]
        models_by_make[make] = (["Other"] + keep) if keep else ["Other"]
        for model in models_by_make[make]:
            vc = df[(df["make"] == make) & (df["model"] == model)]["variant"].value_counts()
            variants_by_model[f"{make}|{model}"] = ["Any"] + [v for v in vc[vc >= 3].index][:80]

    cities = [c for c in df["city"].value_counts().index[:200]]
    fuels = sorted(df["fuel"].dropna().unique().tolist())
    transmissions = sorted(df["transmission"].dropna().unique().tolist())

    return {
        "makes": makes,
        "models_by_make": models_by_make,
        "variants_by_model": variants_by_model,
        "cities": cities,
        "fuels": fuels,
        "transmissions": transmissions,
        "year_min": 1990,
        "year_max": int(df["year"].max()),
    }


def main() -> None:
    data = build_options()
    config.OPTIONS_PATH.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {config.OPTIONS_PATH} ({config.OPTIONS_PATH.stat().st_size / 1024:.1f} KB, "
          f"{len(data['makes'])} makes)")


if __name__ == "__main__":
    main()
