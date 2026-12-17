# Plan

## Goal
Predict the asking price of a used car in Pakistan from its specs, trained on
live PakWheels marketplace data, served through a small web app.

## Why this shape of solution
- PakWheels exposes **no public API**. Public listing pages are the only source.
- Their **search-results pages** embed the exact price and all core specs for
  ~35 cars each. Sweeping a few thousand pages covers the entire (~69k) live
  inventory — far cheaper than one request per car.
- **Detail pages** add price-relevant facts that only live there: assembly
  (local vs imported), registered city, colour, body type, feature list.
  Worth one request per car.
- The task is **regression with genuine noise** (condition, urgency, negotiation
  are not in the data). Success = low median % error and beating a strong
  "median price for same make/model/year" baseline — not exact matches.

## Stages

### v0 — recon  ✅
- Confirmed no API; enumerated sitemaps (69,297 live listings).
- Mapped the search-card and detail-page DOM; validated field extraction.

### v1 — core dataset + model  ✅ (built, running)
1. Crawl search pages (`scrape.py`, resumable, deduped) → ~40-69k listings.
2. Clean + engineer features (`clean.py`, `features.py`).
3. Train LightGBM (`train.py`) on log(price), category-aware, L1 objective.
4. Baseline comparison + 5-fold CV.

### v2 — enrichment  ⏳ next
5. Crawl detail pages (`enrich.py`) → assembly, body type, colour, features.
6. Re-clean (join enrichment) + re-train; measure lift vs v1.

### v3 — reporting + app  ⏳
7. Error breakdowns by brand / price band / city (`evaluate.py`).
8. FastAPI + UI wired to the final model (`app/`).
9. README + one-command reproduction.

## Modelling decisions
- **Target**: `log1p(price)` — prices are heavy-tailed (PKR 0.25M → 175M).
  Predicting in log space keeps the loss proportionate across price bands.
- **Objective**: LightGBM `regression_l1` (median) — robust to the luxury tail;
  optimises typical error rather than being dragged by outliers.
- **Categoricals**: native LightGBM categorical handling for make/model/city/
  fuel/transmission/body_type/colour/assembly/registered_in, with rare
  categories (count < 8) collapsed to `__other__` so inference is stable on
  unseen values.
- **Evaluation**: 20% holdout + 5-fold CV; always beside the median-by
  (make, model, year) baseline. Intervals come from held-out relative-error
  quantiles, not a guess.

## Known limits
- Asking prices ≠ sale prices (asphalt price is optimistic).
- Feature completeness depends on sellers filling in specs; many do not.
- Condition, service history, accidents, number of owners are mostly absent.
