"""Clean the raw scrape and build the modelling dataset.

    python -m carpred.clean          # -> data/processed/cars.csv (+ .parquet)
"""
from __future__ import annotations

import re
import sqlite3
from datetime import datetime

import pandas as pd

from . import config

CURRENT_YEAR = datetime.now().year

# Plausibility bounds for a used-car asking price in PKR.
PRICE_MIN = 150_000          # PKR 1.5 lac
PRICE_MAX = 300_000_000      # PKR 30 crore
YEAR_MIN = 1990

_MAKE_FIX = {
    "kia": "Kia", "mercedes benz": "Mercedes-Benz", "mercedes-benz": "Mercedes-Benz",
    "bmw": "BMW", "mg": "MG", "byd": "BYD", "gmc": "GMC", "kia motors": "Kia",
}

# Imported (JDM/grey-import) models price very differently from locally
# assembled ones. Shared with validation/live-prediction code.
IMPORTED_MODELS = {
    "vezel", "vitz", "aqua", "prius", "juke", "note", "fit", "freed",
    "terios", "move", "wagon r", "every", "alto lapin", "kcar", "tanto",
    "land cruiser", "prado", "prius alpha", "harrier", "elgrand", "civic (reborn)",
}


def _norm_make(m: str) -> str:
    key = str(m).strip().lower()
    return _MAKE_FIX.get(key, str(m).strip().title())


def _norm_text(s: str | None) -> str | None:
    if s is None:
        return None
    s = re.sub(r"\s+", " ", str(s)).strip()
    return s or None


def load_raw() -> pd.DataFrame:
    conn = sqlite3.connect(config.RAW_LISTINGS_DB)
    df = pd.read_sql_query("SELECT * FROM listings", conn)
    conn.close()
    return df


ENRICH_COLS = [
    "registered_in", "color", "assembly", "body_type", "feature_count",
    "has_alloy", "has_sunroof", "has_airbags", "has_ac", "has_power_steer",
]

# Extra trim/feature flags derived from the stored feature list (a strong
# proxy for a car's trim level and therefore its price).
FLAG_PATTERNS = {
    "has_abs": ("abs",),
    "has_keyless": ("keyless entry",),
    "has_push_start": ("push start",),
    "has_cruise": ("cruise control",),
    "has_climate": ("climate control",),
    "has_rear_camera": ("rear camera",),
    "has_front_camera": ("front camera",),
    "has_cam_360": ("360 camera",),
    "has_parking_sensors": ("parking sensors",),
    "has_android_auto": ("android auto",),
    "has_carplay": ("apple carplay",),
    "has_led_lights": ("led headlights",),
    "has_fog_lights": ("front fog lights",),
    "has_power_seats": ("power seats",),
    "has_heated_seats": ("heated seats",),
    "has_ventilated_seats": ("ventilated seats",),
    "has_panoramic": ("panoramic sunroof",),
    "has_paddle": ("paddle shifters",),
    "has_hud": ("head up display", "hud"),
    "has_tpms": ("tyre pressure",),
    "has_rear_ac": ("rear ac vents",),
    "has_steering_switches": ("steering switches",),
    "has_navigation": ("navigation",),
}
EXTRA_FLAGS = list(FLAG_PATTERNS)


def load_enrichment() -> pd.DataFrame:
    conn = sqlite3.connect(config.RAW_LISTINGS_DB)
    try:
        df = pd.read_sql_query(
            f"SELECT ad_id, {', '.join(ENRICH_COLS)}, features FROM enrichment", conn
        )
    except Exception:
        df = pd.DataFrame(columns=["ad_id", *ENRICH_COLS, "features"])
    conn.close()
    # Derive extra feature flags from the stored "A|B|C" feature list.
    feats = df["features"].fillna("").str.lower() if "features" in df.columns else None
    for col, needles in FLAG_PATTERNS.items():
        df[col] = (
            feats.apply(lambda s: int(any(n in s for n in needles))).astype(float)
            if feats is not None else float("nan")
        )
        df.loc[feats.isna() | (feats == ""), col] = float("nan")
    return df


def _model_lookup(enrich: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Derive per-(make, model) modal values for fields that are model-determined.

    Assembly and body type rarely vary within a model, and colour/features are
    only known for sampled cars. We learn the mode of each from whatever detail
    pages we have, then propagate it to every listing of that model.
    """
    if enrich.empty:
        return raw
    key = raw[["ad_id", "make", "model"]]
    e = enrich.merge(key, on="ad_id", how="inner")
    if e.empty:
        return raw

    derived_cols = ["assembly", "body_type", "color"]
    for col in derived_cols:
        if col not in e.columns or col not in raw.columns:
            continue
        mode = (e.dropna(subset=[col])
                 .groupby(["make", "model"])[col]
                 .agg(lambda s: s.mode().iat[0] if not s.mode().empty else None))
        lookup = raw.set_index(["make", "model"]).index.map(mode)
        lookup = pd.Series(lookup, index=raw.index)
        raw[col] = raw[col].fillna(lookup)
    return raw


def build_dataset(df: pd.DataFrame | None = None, save: bool = True) -> pd.DataFrame:
    df = load_raw() if df is None else df.copy()
    n0 = len(df)

    # --- required fields -------------------------------------------------
    df = df.dropna(subset=["price", "make", "model", "year"])
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df.dropna(subset=["price", "year"])

    # --- plausibility filter --------------------------------------------
    df = df[(df["price"] >= PRICE_MIN) & (df["price"] <= PRICE_MAX)]
    df = df[(df["year"] >= YEAR_MIN) & (df["year"] <= CURRENT_YEAR + 1)]

    # --- normalise -------------------------------------------------------
    df["make"] = df["make"].map(_norm_make)
    df["model"] = df["model"].map(lambda s: _norm_text(s))
    df["variant"] = df["variant"].map(_norm_text)
    df["city"] = df["city"].map(lambda s: _norm_text(s))
    df["fuel"] = df["fuel"].fillna("Unknown").str.strip()
    df["transmission"] = df["transmission"].fillna("Unknown").str.strip()

    df["year"] = df["year"].astype(int)
    df["mileage_km"] = pd.to_numeric(df["mileage_km"], errors="coerce")
    df["mileage_missing"] = df["mileage_km"].isna().astype(int)
    df["engine_cc"] = pd.to_numeric(df["engine_cc"], errors="coerce")

    # --- feature engineering --------------------------------------------
    df["age"] = (CURRENT_YEAR - df["year"]).clip(lower=0)
    # Mileage: 0/null for brand-new listings -> treat as 0; clip absurd values.
    # The ``mileage_missing`` flag keeps the "seller didn't fill it in" signal.
    df["mileage_km"] = df["mileage_km"].fillna(0).clip(lower=0, upper=1_000_000)
    df["km_per_year"] = df["mileage_km"] / df["age"].clip(lower=1)
    df["engine_cc"] = df["engine_cc"].where(df["engine_cc"].between(600, 8000))
    df["is_automatic"] = (df["transmission"].str.lower() == "automatic").astype(int)

    # Imported (JDM/grey-import) models typically price very differently from
    # locally assembled ones. This is a coarse but effective signal.
    df["is_imported_model"] = df["model"].fillna("").str.lower().apply(
        lambda m: int(any(k in m for k in IMPORTED_MODELS))
    )

    # --- dedupe ----------------------------------------------------------
    before = len(df)
    df = df.drop_duplicates(subset=["ad_id"])

    # --- enrichment join (detail-page fields; may be partially missing) ---
    enrich = load_enrichment()
    df = df.merge(enrich, on="ad_id", how="left")
    # Propagate model-determined fields (assembly/body type/colour) from the
    # sampled detail pages to every listing of the same model.
    df = _model_lookup(enrich, df)
    for c in ("registered_in", "color", "assembly", "body_type"):
        if c in df.columns:
            df[c] = df[c].map(_norm_text)
    # Last-resort assembly: known JDM/imported models vs locally assembled.
    if "assembly" in df.columns:
        fallback = df["is_imported_model"].map({1: "Imported", 0: "Local"})
        df["assembly"] = df["assembly"].fillna(fallback)

    # --- trim to modelling columns --------------------------------------
    cols = [
        "ad_id", "make", "model", "variant", "city", "year", "age",
        "mileage_km", "mileage_missing", "km_per_year", "engine_cc", "fuel",
        "transmission", "is_automatic", "is_imported_model", "price", "url",
        *ENRICH_COLS, *EXTRA_FLAGS,
    ]
    df = df[[c for c in cols if c in df.columns]].reset_index(drop=True)

    if save:
        df.to_csv(config.DATASET_CSV, index=False)
        try:
            df.to_parquet(config.DATASET_PARQUET, index=False)
        except Exception:
            pass

    print(f"raw rows            : {n0}")
    print(f"after cleaning      : {len(df)}")
    print(f"dropped (null/range): {n0 - len(df)}")
    print(f"dropped dupes       : {before - len(df)}")
    print(f"price  min/med/max  : {df['price'].min():,.0f} / "
          f"{df['price'].median():,.0f} / {df['price'].max():,.0f}")
    print(f"top makes           : "
          f"{df['make'].value_counts().head(8).to_dict()}")
    return df


def main() -> None:
    build_dataset()


if __name__ == "__main__":
    main()
