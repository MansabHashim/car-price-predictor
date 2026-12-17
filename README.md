# Pakistan Car Price Predictor

A machine-learning model that estimates the market price of a used car in
Pakistan, trained on live [PakWheels](https://www.pakwheels.com) marketplace
listings, wrapped in a public landing site with an embedded calculator and an
honest accuracy dashboard.

> **Live URL:** `https://car-price-predictor.up.railway.app/` (placeholder —
> replace with the Railway domain once deployed, see [Deploy on Railway](#deploy-on-railway)).
> The canonical/Open Graph tags in `app/static/index.html` are rewritten at
> runtime to whatever origin serves the page, and the static fallback should be
> updated after the first deploy.

## What it does

Given a car's specs — make, model, variant, year, mileage, engine size, fuel,
transmission and city — the model returns an estimated asking price plus an
honest, band-calibrated range and a confidence label.

It is a **regression** model, not an oracle. Two identical cars routinely sell
for different prices based on condition, urgency and negotiation that no listing
captures. Treat the estimate as a well-informed benchmark for the *asking*
price, not a valuation.

**Real cars at that price.** Every estimate is shown alongside the top 10
actual PakWheels listings whose asking price falls inside the predicted range:
the count of listings in the range, the median asking price there, a mix of
direct comparables (same make & model, capped at 6) and the nearest other cars
that money buys, each linking to the live PakWheels ad. When the range holds
fewer than 10 cars the nearest-priced cars outside it are shown and labelled
"just outside". The listings come from the baked crawl snapshot (date shown in
the panel), not a live scrape on every request, so a seller may have removed an
ad since; the panel links to PakWheels for current availability.

### Pages

| Route | What it is |
| --- | --- |
| `/` | Landing page: hero, live accuracy strip, sample chips, embedded calculator with real market listings at the predicted price, how-it-works, FAQ and disclaimer |
| `/dashboard` | Model dashboard: headline summary, model-vs-baseline bars, APE histogram, calibration, scatter, accuracy slices, worst-miss error deep-dive, live PakWheels validation, model history |
| `/api/*` | JSON endpoints (see [API](#api)) |

## Results

Measured on the 20% held-out split the model never saw during training
(`models/holdout.parquet`, out-of-fold predictions) and on 5-fold CV. The
baseline is "median asking price of the same make, model and year" — a strong
benchmark for this task.

| Metric | Model (holdout) | Baseline (holdout) | 5-fold CV |
| --- | --- | --- | --- |
| Median absolute % error | **5.20%** | 7.17% | 5.22% |
| Within ±10% | **73.3%** | 63.2% | 73.2% |
| Within ±20% | **90.9%** | 86.6% | 91.2% |
| Within ±30% | **96.4%** | 94.4% | 96.4% |
| MAE | **PKR 344,933** | PKR 449,477 | PKR 338,830 |
| R² | **0.932** | 0.917 | 0.936 |

- **23.3% lower MAE than the baseline**; 70,296 listings, 17 features,
  3-member LightGBM ensemble (Huber + Huber seed + L1) on `log1p(price)`,
  best iteration ≈ 2,100.
- **Live PakWheels check** (`POST /api/validate-live?pages=2`, 2026-12-17):
  50 fresh listings, median error **3.6%**, **96% within ±20%**, MAE
  PKR 216,924. That is within ~1.6 pts of the holdout, consistent with the
  holdout distribution (small sample, so expect ±2 pts of noise between runs).
- **Adaptive intervals:** low/high bounds are the p10/p90 of held-out relative
  error *for the predicted price band* (cheap cars get a wider range, mid-range
  cars a tighter one, expensive/imported cars a wider one again). The
  confidence label is derived from that calibrated width.

### Decision gate status

| Gate | Target | Current | Status |
| --- | --- | --- | --- |
| Median APE | ≤ 5.0% | 5.20% | just short |
| Within ±20% | ≥ 91% | 90.9% | essentially at gate |
| Live vs holdout | within 1–2 pts | 3.6% vs 5.2% | pass (small live sample) |
| No leakage | out-of-fold only | holdout.parquet only | pass |

The gap to the 5.0% target is ~0.2 pts — inside the run-to-run noise of a single
holdout split. What was tried, honestly, on the same split (see
`models/history.json` and the experiments below):

- Re-running the best historical hyperparameters (`huber, alpha=0.1, lr=0.03,
  num_leaves=96, min_count=12`) reproduced **5.20% / 90.9%**, not the 4.99%
  logged in history run 2. Run 2 came from an earlier feature set that included
  detail-page-only fields; once features were restricted to what the web form
  actually collects, the honest number settled at ~5.2%.
- Combined categoricals (`model|variant`, `make|model`) plus `log(mileage)` and
  `age × mileage` **did not help** (5.243% vs 5.203% single-member, ±20 slightly
  down) and were not adopted.
- Adding more ensemble members / a fifth target-encoding feature and
  per-band multiplicative recalibration were tested; gains were nil or negative
  (per-band scaling: 5.214% vs 5.204%) and were not adopted.
- What **was** adopted: band-calibrated intervals (cheap-car coverage went from
  62% to 80% at the same nominal 80% interval), zlib-compressed model artifacts
  (118 MB → 48 MB with no accuracy change), and precomputed options
  (28.9 KB) so the API does not scan the 27 MB dataset per request.

## How it works

```
PakWheels search pages ──► scraper ──► SQLite ──► clean ──► features ──► LightGBM ──► API ──► web UI
        (bulk, ~35 cars/page)                       ▲
PakWheels detail pages ──► enricher ─────────────────┘   (assembly, colour, body type, features)
```

Each PakWheels **search-results page** renders ~35 listings, and each listing
card embeds the exact asking price plus every core spec — so a sweep of a few
thousand pages covers the whole marketplace without hitting a detail page per
car. **Detail pages** are then fetched once per listing to add the fields that
PakWheels only shows there (body type, assembly, colour, registered-in,
feature list). The model uses only fields the web form can supply; body type
and assembly are imputed from per-(make, model) priors stored in the bundle.

## Project layout

```
src/carpred/
  config.py     paths (env-overridable), crawl politeness settings
  parse.py      search-page HTML -> structured listing records
  scrape.py     resumable async crawler (search pages) -> SQLite
  enrich.py     detail-page crawler -> enrichment table
  clean.py      cleaning, filters, feature engineering -> data/processed/cars.csv
  features.py   shared design-matrix builder (train + inference) + price bands
  train.py      LightGBM ensemble training, CV, baseline, adaptive intervals, metrics
  predict.py    load model, predict with a band-calibrated interval
  options.py    precompute the form option lists -> models/options.json
  listings.py   listings index + comparable-listing selector for the market panel -> models/listings.parquet
  evaluate.py   error breakdowns by make / price band / city -> report.json
  dashboard.py  dashboard dataset (scatter, histograms, slices, worst misses) -> dashboard.json
  validate.py   held-out + live PakWheels validation -> validation.json / validation_live.json
  improve.py    closed loop: rebuild -> tune -> ensemble retrain -> re-validate
app/
  main.py       FastAPI app, preloads model + options on startup
  static/index.html      landing page with the embedded calculator
  static/dashboard.html  model dashboard
  static/site.css, site.js, favicon.svg, og.png   shared theme, nav, assets
models/         price_model.joblib, metrics.json, dashboard.json, options.json,
                listings.parquet, listings_meta.json, validation.json,
                validation_live.json, holdout.parquet, history.json, report.json
tests/          pytest suite (features + API contract)
Dockerfile, .dockerignore, docker-compose.yml, railway.json, requirements.txt
data/raw/         crawler DB/JSONL/logs (never committed or copied into images)
data/processed/   cars.csv / cars.parquet (derived; ignored by git, rebuild with carpred.clean)
```

Tracked in git: app code, pipeline, tests, `models/` artifacts (incl. the 48 MB
compressed model) and the config files. Not tracked: `.venv/`, `data/raw/`,
`data/proxies/`, `data/processed/`, `.env`, logs, caches and
`models/validation_live.json`.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e ".[dev]"     # editable install + pytest, notebooks
```

Runtime deps are pinned in `requirements.txt`. `pyproject.toml` splits the
optional HTML-parsing dependency into a `crawler` extra (also included in
`requirements.txt` so `/api/validate-live` works inside the image) and test /
notebook tooling into `dev`.

## Run the pipeline

```bash
# 1. crawl the marketplace (resumable; safe to stop and re-run)
.venv/bin/python -m carpred.scrape --max-page 2900 --concurrency 4 --delay 0.6

# 2. enrich with detail-page fields (resumable)
.venv/bin/python -m carpred.enrich --concurrency 6 --delay 0.4

# 3. build the modelling dataset
.venv/bin/python -m carpred.clean

# 4. tune + train the ensemble + refresh every report (the improvement loop)
.venv/bin/python -m carpred.improve

# alternative: retrain with defaults + refresh the dashboard
.venv/bin/python -m carpred.train
.venv/bin/python -m carpred.dashboard
.venv/bin/python -m carpred.options      # rebuild models/options.json after data changes
.venv/bin/python -m carpred.listings     # rebuild models/listings.parquet (market listings shown under the calculator)

# 5. validate against held-out listings, and against live PakWheels pages
.venv/bin/python -m carpred.validate
.venv/bin/python -m carpred.validate --live 3

# 6. serve the app
.venv/bin/uvicorn app.main:app --reload --port 8000
#    http://localhost:8000            landing page + calculator
#    http://localhost:8000/dashboard  accuracy dashboard
```

Quick smoke run: `--max-page 20` for the scraper and `--limit 100` for the
enricher.

## API

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/api/health` | `{ok, model, model_exists, model_loaded, started_at}` — used as the container health check |
| GET | `/api/options` | Makes, models by make, variants by model, cities, fuels, transmissions, year range, and headline metrics. Served from cached `models/options.json` (CSV fallback) |
| POST | `/api/predict` | Body: `make, model, variant, year, mileage_km, engine_cc, fuel, transmission, city` → `predicted_price, low, high, confidence, model_mae, median_ape, input, listings` |
| GET | `/api/listings?low=&high=&make=&model=&year=&city=&limit=` | Top real listings in a price range (default 10, max 30): `summary` (count in range, median asking price, snapshot date) + `rows` with ad URL, specs, price, `match` (`same model`/`same make`/`other make`) and `in_range`. Same selector `/api/predict` embeds as `listings` |
| GET | `/api/dashboard` | Full dashboard dataset (`models/dashboard.json`, ~85 KB) |
| GET | `/api/validation` | Held-out validation sample (out-of-fold) |
| GET | `/api/validation/live` | Last persisted live PakWheels validation (404 if none) |
| POST | `/api/validate-live?pages=1..5` | Fetches fresh PakWheels search pages, scores the model, persists to `validation_live.json` (non-blocking lock; returns 409 if one is already running) |

### Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8000` | Port uvicorn / the container listens on (Railway sets this) |
| `CARPRED_MODELS_DIR` | `./models` | Read-only model + report artifacts |
| `CARPRED_DATA_DIR` | `./data` | Dataset directory (only used by the CSV fallback for `/api/options`) |
| `CARPRED_STATE_DIR` | `CARPRED_MODELS_DIR` | Writable state (`validation_live.json`); set to `/app/state` in Docker |

## Tests

```bash
.venv/bin/python -m pytest
```

`tests/test_features.py` covers the feature matrix (columns, dtypes, unseen
categories) and prediction output (sane price, ordered interval, adaptive
per-band intervals and confidence). `tests/test_listings.py` covers comparable
selection (same-model cap, in-range priority, top-up flagged `in_range: false`,
JSON safety, baked index shape). `tests/test_api.py` covers the page routes,
health, options, predict (including 422 validation and the embedded listings),
`/api/listings`, dashboard and validation payload contracts, plus the
holdout-report path regression.

## Docker

The image bakes in the runtime artifacts from `models/` (compressed model
~48 MB, metrics, dashboard, options, validation, holdout predictions) so the
container needs no dataset or network access for predictions. `data/raw/`,
`.venv/`, `.env`, logs and `models/validation_live.json` are excluded via
`.dockerignore`.

```bash
docker build -t car-price-predictor .
docker run --rm -p 8000:8000 car-price-predictor
# or, with the compose file:
docker compose up --build
```

- Base: `python:3.12-slim`, `libgomp1` for LightGBM, runs as non-root uid 10001.
- `HEALTHCHECK` calls `/api/health` through Python's stdlib (no curl in the image).
- The command honours Railway's `$PORT`: `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1`.
- Model, options and dashboard data are preloaded in the FastAPI lifespan hook,
  so the first `/api/predict` after a cold start does not pay model-load cost.

### Artifact strategy

Model artifacts stay **inside the image** (simplest, self-contained, ~48 MB
compressed model + ~1.3 MB listings index + ~130 KB of JSON reports). The raw
crawl dataset and detail-page enrichment table are **not** in the image;
`/api/options` reads the precomputed `models/options.json` and the calculator
reads `models/listings.parquet` (a 12-column serving slice of the 70,296
crawled listings, with the crawl timestamp in `listings_meta.json`).
Live validation writes to `CARPRED_STATE_DIR` (`/app/state` in Docker) — on an
ephemeral container that write is lost on redeploy. Mount a volume at `/app/state`
to persist it; otherwise the app starts with no live result and the dashboard
falls back to the held-out sample.

## Deploy on Railway

`railway.json` is committed (Dockerfile builder, health check `/api/health`,
restart on failure, start command honouring `$PORT`). To deploy from a machine
with Railway credentials:

```bash
# one-time
npm i -g @railway/cli
railway login
railway init                      # create a project in this directory
railway variables set CARPRED_STATE_DIR=/app/state   # optional, see volume below
railway up                        # builds the Dockerfile and deploys
railway domain                    # generate the *.up.railway.app domain
```

Or connect the GitHub repo (`MansabHashim/car-price-predictor`) in the Railway
dashboard, choose "Deploy from Dockerfile", and Railway will use `railway.json`
automatically. Recommended settings:

- **Health check path:** `/api/health` (already in `railway.json`).
- **Memory:** ~512 MB–1 GB is comfortable (48 MB model + ~150 MB Python/LightGBM,
  options served from precomputed JSON). One uvicorn worker.
- **Volume (optional):** mount at `/app/state` and set
  `CARPRED_STATE_DIR=/app/state` to persist live-validation results across
  redeploys.
- **Variables:** none required; `PORT` is injected by Railway. Never commit
  `.env` (it holds a proxy credential used only by the crawler).

### Post-deploy smoke tests

```bash
BASE=https://<your-domain>
curl -s -o /dev/null -w '%{http_code}\n' $BASE/
curl -s -o /dev/null -w '%{http_code}\n' $BASE/dashboard
curl -s $BASE/api/health
curl -s $BASE/api/options | python -m json.tool | head -20
for car in \
  '{"make":"Toyota","model":"Corolla","variant":"Altis Automatic 1.6","year":2018,"mileage_km":60000,"engine_cc":1600,"fuel":"Petrol","transmission":"Automatic","city":"Lahore"}' \
  '{"make":"Suzuki","model":"Alto","variant":"VXL AGS","year":2022,"mileage_km":35000,"engine_cc":660,"fuel":"Petrol","transmission":"Automatic","city":"Islamabad"}' \
  '{"make":"Honda","model":"Civic","variant":"Oriel 1.8 i-VTEC CVT","year":2021,"mileage_km":45000,"engine_cc":1800,"fuel":"Petrol","transmission":"Automatic","city":"Karachi"}'; do
  curl -s -X POST $BASE/api/predict -H 'Content-Type: application/json' -d "$car"; echo
done
curl -s -o /dev/null -w '%{http_code}\n' $BASE/api/dashboard
curl -s -o /dev/null -w '%{http_code}\n' $BASE/api/validation
curl -s -X POST "$BASE/api/validate-live?pages=2" | head -c 400; echo
```

Expected local reference outputs (2026-12-17 model): Corolla Altis 2018 →
PKR 48.6 lac (high confidence, range 44.8–53.4 lac); Alto VXL AGS 2022 →
PKR 29.2 lac (medium, 25.5–33.0 lac); Civic Oriel 2021 → PKR 59.6 lac (high,
54.9–65.5 lac).

Monitoring: Railway deployment logs show the startup preload lines and the
`/api/health` check; add an uptime ping on `/api/health` if desired. An optional
GitHub Action can run `pytest` and `docker build` on push; Railway
auto-deploys `main` when the repo is connected.

## Local smoke test (already verified)

- `pytest`: 18 passed.
- `GET /`, `/dashboard`, `/api/health`, `/api/options`, `/api/dashboard`,
  `/api/validation`, `/api/validation/live` → 200; `POST /api/predict` → sane
  prices plus 10 real listings in the predicted range; `POST /api/validate-live?pages=2`
  → 200 in ~8 s, persisted.
- `dashboard.json` → 84.8 KB; `options.json` → 28.9 KB; `listings.parquet` →
  1.3 MB (70,296 listings, crawl snapshot 2026-12-16 19:59 UTC); `og.png` → 96 KB.
- Market listings UI checked in headless Chromium at 1440 px and 390 px: card
  renders 10 linked PakWheels ads under the calculator, no console errors, no
  horizontal overflow; sampled ad URL returned HTTP 200 from PakWheels.
- Docker: image builds in ~2 min and was run locally — healthy in ~4 s,
  `/api/validation` 200, `POST /api/validate-live?pages=1` persisted to
  `/app/state`, `HEALTHCHECK` → `healthy`. (Rebuild the image after adding the
  listings index before deploying.)

## Notes on politeness & legality

The crawler is deliberately conservative (low concurrency, per-request delay,
jitter, retries, no login, respect for `robots.txt`). It reads only public
listing pages. Scraping may still be restricted by PakWheels' terms of service —
this project is for personal/educational use; check their terms before any
redistribution of the data, and keep request rates low.
