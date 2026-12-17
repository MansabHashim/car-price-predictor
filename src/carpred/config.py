"""Project-wide configuration and paths.

Paths default to the repository layout and can be overridden with environment
variables (useful for Docker / Railway where the model may live on a volume):

    CARPRED_MODELS_DIR  read-only model + report artifacts (default: ./models)
    CARPRED_DATA_DIR    dataset directory (default: ./data)
    CARPRED_STATE_DIR   writable state (live validation results); defaults to
                        CARPRED_MODELS_DIR. Set this to a mounted volume on
                        hosts with an ephemeral filesystem.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.getenv("CARPRED_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = Path(os.getenv("CARPRED_MODELS_DIR", ROOT / "models"))
STATE_DIR = Path(os.getenv("CARPRED_STATE_DIR", MODELS_DIR))

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
try:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    # A read-only state dir should not crash import; live writes surface errors.
    pass

# --- PakWheels crawl settings -------------------------------------------------
BASE_SEARCH_URL = "https://www.pakwheels.com/used-cars/search/-/"
USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.2 Safari/605.1.15",
]

# Politeness: keep total concurrency low and space requests out. We are a guest
# on someone else's infrastructure; this is deliberately conservative.
CONCURRENCY = 4
REQUEST_DELAY_SEC = 0.6           # base delay per worker between requests
REQUEST_JITTER_SEC = 0.5          # random extra delay
REQUEST_TIMEOUT_SEC = 30
MAX_RETRIES = 4
RETRY_BACKOFF_SEC = 2.0

# The unfiltered search caps out before this page (3000 -> HTTP 302).
MAX_PAGE = 3000                   # upper bound; crawl stops early on empty/redirect

RAW_LISTINGS_DB = RAW_DIR / "listings.db"
RAW_LISTINGS_JSONL = RAW_DIR / "listings_raw.jsonl"
DATASET_CSV = PROCESSED_DIR / "cars.csv"
DATASET_PARQUET = PROCESSED_DIR / "cars.parquet"

MODEL_PATH = MODELS_DIR / "price_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
HOLDOUT_PATH = MODELS_DIR / "holdout.parquet"
OPTIONS_PATH = MODELS_DIR / "options.json"
DASHBOARD_PATH = MODELS_DIR / "dashboard.json"
# Serving copy of the crawled listings (the calculator shows real cars at the
# predicted price); the 23 MB dataset itself is not shipped.
LISTINGS_PATH = MODELS_DIR / "listings.parquet"
LISTINGS_META_PATH = MODELS_DIR / "listings_meta.json"
# The holdout report is a build artifact produced by training, so it ships with
# the model and is read from MODELS_DIR — not from STATE_DIR, which differs in
# the container (CARPRED_STATE_DIR=/app/state) and would hide the baked copy.
VALIDATION_PATH = MODELS_DIR / "validation.json"
# Live validation is mutable runtime state; on hosts with an ephemeral
# filesystem it disappears unless STATE_DIR is a mounted volume.
VALIDATION_LIVE_PATH = STATE_DIR / "validation_live.json"
