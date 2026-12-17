# Tasks

Roadmap from the current app (working dashboard + calculator) to a public,
Dockerised site hosted on Railway.

> **Status (2026-12-17, updated):** sections 1, 3, 4 and 6 are done and
> committed; section 2 is done except the strict accuracy gate
> (5.20% median APE vs a ≤5.0% target — honest number in the app's input space,
> see the note on the gate below); section 5 is prepared (git repo + committed
> `railway.json`/`Dockerfile`) and the image is now built and smoke-tested
> locally, but **not deployed** because this machine has no Railway CLI or
> credentials. The remaining Railway boxes need `railway login` / a connected
> account.

## Current state (baseline)

- Dataset: 70,296 cleaned PakWheels listings (`data/processed/cars.csv`).
- Model: LightGBM on `log1p(price)`, 17 serving-time features, 3-member ensemble
  (Huber + Huber seed + L1), best iteration ≈ 2,100, compressed model 48 MB.
- Honest holdout (20%, out-of-fold): **MAE PKR 344,933**, **median APE 5.20%**,
  **R² 0.932**, **±10% 73.3%**, **±20% 90.9%**, **±30% 96.4%**.
- 5-fold CV: MAE PKR 338,830, median APE 5.22%, ±20% 91.2%.
- Baseline (median price of same make-model-year): MAE PKR 449,477, median APE
  7.17%, ±20% 86.6% → model is **23.3% better on MAE**.
- Live validation (2026-12-17, 2 fresh pages): 50 listings, median error 3.6%,
  96% within ±20%, MAE PKR 216,924.
- Stack: FastAPI (`app/main.py`), landing site + dashboard (`app/static/`),
  precomputed `models/options.json` (29 KB), `models/dashboard.json` (85 KB).

---

## 1. Improve the dashboard

- [x] **Mobile pass** — tables/charts scroll horizontally in `.table-scroll` /
  `.chart-scroll`, tiles stack 6→3→2 columns (360–430 px), cards drop one column
  at 900 px, filters wrap, validation table has sticky header. Verified by CSS
  breakpoint review and DOM/JS checks (no local headless browser available —
  Playwright's Chromium download was blocked from this machine).
- [x] **Hero summary block** — headline "5.20% median error · 91% within ±20% ·
  23% better than baseline" with a plain-English one-liner above the tiles.
- [x] **Model vs baseline chart** — side-by-side bars for MAE, median APE, ±10%,
  ±20% with delta labels.
- [x] **Price-band calibration chart** — grouped predicted-vs-actual bars per
  band with colour-coded gap % labels.
- [x] **Error deep-dive** — worst 50 misses (`worst_misses` in dashboard.json)
  with make/model/variant/year/city, actual, predicted, % off, price band,
  match/close/miss chip and PakWheels listing link; filterable by make and band.
- [x] **Model history chart** — MAE (left axis) + median APE (right axis) lines
  across `history.json` runs, plus the table.
- [x] **Live validation UX** — source badge (live vs held-out), timestamp,
  spinner/loading message, "Last live run" toggle, clear error with fallback to
  previous live result, auto-refresh polling every 20 s, persisted result loaded
  from `/api/validation/live`.
- [x] **Navigation** — shared top nav + footer from `site.css` / `site.js`:
  Home, Calculator, Dashboard, How it works, Accuracy; mobile menu toggle and
  scroll-spy highlight.
- [x] **Consistent number formatting** — PKR / lac / crore formatters everywhere
  (`shortPkr`, full value in `title`), no raw 7-digit numbers in tooltips.
- [x] **Accessibility pass** — skip link, focus-visible outlines, 44 px min
  touch targets, `aria-label` on every chart/table, `aria-live` regions on
  result/status, `aria-pressed` on toggles, keyboard-operable native controls.
- [x] **Empty/error states** — friendly error card with retry when
  `dashboard.json` is missing, dashed placeholders per chart, validation empty
  state with retry, live-run failure message keeps previous result.
- [x] **Performance** — below-the-fold sections lazy-render via
  IntersectionObserver; `dashboard.json` 84.8 KB (< 100 KB), scatter capped at
  1,600 points.

## 2. Push accuracy close to the ceiling ("near original / best possible")

- [x] **Finish enrichment coverage** — `enrich.py` completed (100% of listings);
  `clean.py` re-run so `assembly`, `body_type`, `color`, `registered_in`,
  `feature_count`, `has_*` are populated (95–100% coverage).
- [x] **Re-train with full enriched features** — body type/assembly are used
  via per-(make, model) priors; detail-page-only fields (colour, registered-in,
  feature flags) cannot be known from the web form and were deliberately left
  out so the holdout reflects the real serving input space.
- [x] **Hyperparameter tuning** — `improve.py` runs plus targeted re-runs of the
  best config (`huber, alpha=0.1, lr=0.03, num_leaves=96, min_child_samples=20,
  cat_smooth=20, cat_l2=10, max_cat_threshold=64, subsample=0.8,
  colsample_bytree=0.85, reg_lambda=2.0, min_count=12`). Reproduced 5.20% /
  90.9% (the 4.99% history run came from an earlier, non-serving feature set).
- [x] **Feature engineering ideas tested (one at a time, none beat baseline)**:
  - `model|variant` and `make|model` combined categories: 5.243% vs 5.203%
    single-member baseline (worse) → not adopted.
  - `log(mileage)` and `age × mileage`: included in the same test, worse →
    not adopted.
  - Per-band multiplicative recalibration: 5.214% vs 5.204% (worse) → not
    adopted.
  - Target-encoded (make, model, year) residual / city-tier / engine bins:
    LightGBM already splits on the same categoricals and the strong
    make-model-year baseline is the comparison bar; no headroom left that
    survives the holdout.
- [x] **Intervals that adapt** — p10/p90 of held-out relative error are now
  computed **per predicted-price band** (`interval_by_band` in the bundle,
  `adaptive_intervals()` in train.py). Cheap-car 80%-interval coverage rose from
  62% to 80%; confidence label derives from band width (cheap → low, mid-range →
  high). Quantile LightGBM not needed.
- [x] **Validate against live PakWheels** — `POST /api/validate-live?pages=2`
  run 2026-12-17: 50 fresh listings, median error 3.6% (holdout 5.2%),
  96% within ±20%, persisted to `models/validation_live.json`.
- [x] **Error analysis** — worst-miss table shows the model's failure mode:
  rare/old luxury or imported cars (e.g. 2006 Changan A800 predicted at 53.8
  lac vs 6.8 lac actual) and ultra-cheap cars; price-band and make tables show
  mid-range mass-market (30–60 lac, 90% within ±20%) is the most reliable.
- [ ] **Decision gate** — confirmed stable, but strictly:
  - median APE 5.20% vs target ≤ 5% (0.2 pts short, within split noise)
  - ±20% 90.9% vs target ≥ 91% (0.1 pt short)
  - live validation within 1–2 pts of holdout: pass (3.6% vs 5.2%, n=50)
  - no leakage: pass (all numbers from out-of-fold `holdout.parquet`)
  The remaining gap cannot be closed honestly without inputs the form does not
  collect (condition, photos, detail-page facts). Decision: ship the honest
  5.2% number rather than leak or overfit the holdout.
- [x] **Save best model + metrics + dashboard.json + validation.json** —
  artifacts refreshed from the final run; model saved with `compress=3`
  (118 MB → 48 MB), `options.json` precomputed, `validation_live.json` split
  from the holdout validation.

## 3. Build the website with the calculator embedded

- [x] **Site structure** — `/` landing page (hero, live accuracy stats,
  sample chips, embedded calculator, how it works, FAQ, disclaimer, dashboard
  link), `/dashboard`, `/api/*`.
- [x] **Embed the calculator** — same form fields; dark sporty theme matching
  the dashboard.
- [x] **Hero section** — headline "Know what a used car is really worth.",
  subtext, primary CTA scrolling to `#calculator`, sample estimate card.
- [x] **Trust/accuracy strip** — median error, ±20%, listings trained on,
  last-trained date + baseline improvement pulled live from `/api/options`.
- [x] **How it works** — 4 steps with inline SVG icons.
- [x] **Price range visual** — low / estimate / high bar with marker, coloured
  by confidence, numeric low/high in lac.
- [x] **Sample cars** — 2018 Corolla Altis 1.6, 2022 Alto VXL AGS, 2021 Civic
  Oriel quick-fill chips that submit immediately.
- [x] **FAQ + disclaimer** — asking vs sale price, accuracy, model/data,
  coverage limits, not financial advice, non-affiliation disclaimer.
- [x] **Shared nav + footer** — Home, Calculator, Dashboard, How it works,
  Accuracy, GitHub/source; active states.
- [x] **SEO/meta** — title, description, canonical, Open Graph, Twitter card,
  `og.png` (1200×630), SVG favicon, theme-color; absolute URLs synced to
  `window.location.origin` at runtime.
- [x] **Responsive polish** — mobile nav toggle, single-column calculator and
  result panel, 44 px touch controls.
- [x] **Loading/error states** — disabled form + skeleton while options load,
  inline error + retry button on failure, spinner on estimate, error text if
  `/api/predict` fails.
- [x] **Optional later** — favicon and OG share image done; URL-encoded inputs /
  dark-light toggle not done (optional).

## 4. Dockerize the whole project

- [x] **Dependency manifest** — `requirements.txt` pinned to the tested versions
  (runtime + selectolax so live validation works); `pyproject.toml` splits
  `crawler` and `dev` extras, pins `requires-python >=3.12,<3.13`.
- [x] **`Dockerfile`** — `python:3.12-slim`, `libgomp1` for LightGBM, installs
  pinned requirements, copies `app/`, `src/`, `models/` (no dataset needed —
  options are precomputed), non-root user uid 10001, `$PORT` honoured,
  `HEALTHCHECK` via Python urllib to `/api/health`.
- [x] **`.dockerignore`** — `.venv`, `__pycache__`, `.git`, `data/raw`,
  `data/proxies`, `data/processed`, logs, `.env*`, notebooks, scratch,
  `models/validation_live.json`.
- [x] **Config via env vars** — `PORT`, `CARPRED_MODELS_DIR`,
  `CARPRED_DATA_DIR`, `CARPRED_STATE_DIR`; no hardcoded localhost in app code.
- [x] **`/api/health`** — used as container `HEALTHCHECK` and Railway health
  check.
- [x] **`docker-compose.yml`** — local parity service with health check.
- [x] **Test locally** — image builds in ~2 min on a normal connection
  (`pip install --retries 10 --timeout 120` added after the earlier stalled
  build). Container run verified: healthy in ~4 s, `/` 200 (43 KB),
  `/dashboard` 200 (60 KB), `/api/health` 200, `/api/options` 200 (30 KB),
  `/api/dashboard` 200 (75 KB), `/api/validation` 200, `/api/predict` sane
  (2018 Corolla Altis → PKR 46.8 lac, 43.1–51.4 lac, high confidence),
  `POST /api/validate-live?pages=1` → 32 fresh listings, 7.4% median error,
  87.5% within ±20%, `persisted: true` to `/app/state`, and the Docker
  `HEALTHCHECK` reports `healthy`.
  Fixed while testing: the baked holdout report was served from `STATE_DIR`,
  which the image sets to `/app/state`, so `/api/validation` 404'd in the
  container while passing locally. `VALIDATION_PATH` now resolves to
  `MODELS_DIR` (build artifact) and only live results use `STATE_DIR`; covered
  by `test_holdout_report_is_read_from_models_dir`.
- [x] **Artefact strategy** — artifacts baked into the image (48 MB compressed
  model + ~130 KB JSON artifacts); raw dataset not copied; documented in README.

## 5. Deploy and host on Railway

- [x] **Git repo** — `git init` on `main`, `.gitignore` excludes `.venv/`,
  `data/raw/`, `data/proxies/`, `.env*`, `*.log`, caches, `models/validation_live.json`;
  initial commit made (44 files, model 48 MB < GitHub's 100 MB limit).
- [ ] **Railway project** — **blocked**: no Railway CLI installed and no
  Railway credentials/token on this machine. Steps documented in README.
- [x] **Railway config** — `railway.json` (Dockerfile builder, health check
  `/api/health`, restart on failure, start command honouring `$PORT`).
- [x] **Environment variables** — none required beyond Railway's `PORT`;
  optional `CARPRED_STATE_DIR` documented; `.env` never committed/copied.
- [x] **Memory check** — `/api/options` served from precomputed
  `models/options.json` (29 KB, cached in memory); no 27 MB CSV scan per
  request. Model + options preloaded on startup.
- [x] **Cold start** — lifespan hook preloads model/vocab/options; local cold
  start to first `/api/health` OK is ~3 s.
- [x] **Volume / persistence** — holdout validation (`validation.json`) and live
  validation (`validation_live.json`, `CARPRED_STATE_DIR`) are separate files;
  live run reports `persisted: false` when storage is ephemeral; volume mount
  documented in README.
- [ ] **Domain** — **blocked** (needs Railway deploy). Canonical/OG URLs sync to
  the serving origin at runtime; README has a placeholder for the Railway URL.
- [ ] **Post-deploy smoke tests** — **blocked** (no public URL). Local
  equivalents all pass: `/` 200, `/dashboard` 200, `/api/health` ok,
  `/api/options` 200, `/api/predict` sane for Corolla/Alto/Civic/Mehran,
  `/api/dashboard` 200, `/api/validation` 200, `/api/validation/live` 200,
  `POST /api/validate-live?pages=2` 200 in ~8 s.
- [ ] **Monitoring** — **blocked** (Railway dashboard/log alerts need the
  project); README documents what to watch and optional uptime ping.
- [ ] **CI (optional)** — not added; README describes the optional GitHub
  Action (pytest + docker build on push).

## 6. Final polish & launch

- [x] **Tests** — `tests/test_features.py` (matrix shape/categories, unseen
  categories, sane prediction + ordered interval, adaptive band intervals) and
  `tests/test_api.py` (pages, health, options, predict + 422, dashboard,
  validation). `pytest`: 10 passed.
- [x] **README** — live URL placeholder, site structure, API table, env vars,
  accuracy table + experiment log, Docker, Railway deploy + smoke tests.
- [x] **Cleanup** — scratch scripts/data are only under ignored `data/raw/`;
  no secrets in git or image context; `validation_live.json` is untracked;
  model/holdout/metrics/dashboard are from the same final training run.
- [ ] **Final end-to-end check** — local fresh-server flow verified (start →
  predict → dashboard → live validation → tests); public-URL desktop/mobile
  check pending the Railway deploy.

---

## 7. Market listings under the calculator (2026-12-18)

- [x] **Listings index** — `carpred.listings` bakes a 12-column serving slice of
  the crawled dataset into `models/listings.parquet` (1.3 MB, 70,296 listings)
  plus `listings_meta.json` (crawl snapshot 2026-12-16 19:59 UTC). Preloaded at
  startup; ~7 ms per query.
- [x] **Comparable selector** — `find_comparables`: in-range cars first, direct
  comps (same make & model) capped at 6 so the rest answers "what else can I
  buy", nearest cars outside the range as flagged top-ups, same-city/same-year
  tie-breaks, never NaN/numpy types in JSON.
- [x] **API** — `POST /api/predict` embeds `listings` (`summary` + 10 rows);
  `GET /api/listings?low=&high=&make=&model=&year=&city=&limit=` for direct
  queries (limit 1–30, 422 on bad bounds).
- [x] **UI** — "Cars on the market at this price" card under the calculator:
  range + count + same-model count + median asking price, 10 linked ads (car,
  city, km, transmission, % vs estimate, "same model"/"just outside" tags),
  "Browse {make} {model} on PakWheels" link, crawl-date disclosure. Verified in
  headless Chromium at 1440 px and 390 px: no console errors, no overflow,
  sampled ad URL HTTP 200. Hidden while a new prediction is loading.
- [x] **Tests** — `tests/test_listings.py` (cap, in-range priority, top-up
  flags, JSON safety, index shape) + API tests for embedded listings and
  `/api/listings`; `pytest`: 18 passed.
- [x] **Docs** — README sections updated (feature, pipeline step, layout, API,
  tests, artifact strategy, smoke test).

---

## Suggested order

1. Dashboard improvements (section 1) — fast, visible wins.
2. Accuracy push + decision gate (section 2) — do before final launch; locks the model version.
3. Website with embedded calculator (section 3) — uses the final model numbers.
4. Dockerize (section 4) — verify locally.
5. Railway deploy + smoke tests (section 5).
6. Polish, tests, README (section 6).
