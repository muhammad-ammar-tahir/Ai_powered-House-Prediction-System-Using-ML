# PropertyAI — Project Development Log

Chronological engineering record for the PropertyAI platform (PSEB AI Bootcamp Project).

---

## Milestone 1 — Stage 1: Dataset Audit & Initial Engineering Strategy
- **Date:** 2026-11-27
- **Task:** Independently audit `property_dataset_lahore_karachi.csv`, verify schema and data quality, assess suitability, and define initial preprocessing and ML architecture strategy.
- **Work Completed:**
  - Created `src/data_audit.py` to perform reproducible verification of dimensions, column types, missingness, duplicates, category-purpose consistency, price parsing, area unit conversions, location hierarchy collisions, and segment correlations.
  - Organized raw dataset copy under `data/property_dataset_lahore_karachi.csv` per project structure.
  - Generated `reports/data_quality_report.md` documenting all verified statistics and engineering recommendations.
- **Important Decisions:**
  - Standardize internal continuous area representation on `size_sqft` (since `size_sqft / size_marla == 272.25` across all 5,643 records, and Karachi `Sq. Yd. * 9` is exact in sq.ft while `size_marla` has 2-decimal rounding).
  - Scope platform strictly to **Houses** in **Lahore** and **Karachi**; treat the 41 missing `property_type` rows as `'Unknown'` rather than forcing `'House'`.
  - Condition all location features on `city` to prevent cross-city DHA Phase 1–8 collisions.
  - Exclude `listing_id`, `price`, `size`, `source_url`, `source_site`, `added`, and `scraped_at` from predictive features.
  - Use group-aware or deduplicated splitting in Stage 2+ to prevent leakage across 103 extra near-duplicate listings and 1 duplicate `source_url`.
- **Actual Results:**
  - Verified 5,643 rows × 20 columns: Lahore Buy (2,061), Lahore Rent (1,006), Karachi Buy (1,538), Karachi Rent (1,038).
  - Verified missing values: `neighbourhood` (73), `beds` (127), `baths` (170), `property_type` (41).
  - Verified `price_pkr` has 0 missing/invalid rows and matches `price` text 100%; `size_sqft` matches parsed `size` text using `272.25 sq.ft/marla` within `0.05 sq.ft`.
  - Observed strong log-linear correlation between `size_sqft` and `price_pkr` (`r = 0.765` to `0.901` across segments).
- **Issues Identified:**
  - 7 exact `location` strings overlap between Lahore and Karachi.
  - 473 of 988 locations appear only once; 1 casing variant (`Wapda Town` vs `WAPDA Town`).
  - 103 extra near-duplicate listings with distinct `listing_id`s pose train-test leakage risk.
  - Rental segment contains occasional commercial/industrial/portion listings inside House listings.
- **Next Steps:**
  - Proceed to **Stage 2 — EDA and Preprocessing**: inspect missing libraries (`matplotlib`, `seaborn`, `fastapi`, `xgboost`, `catboost` in `.venv` or environment), implement `src/preprocessing.py` and EDA script, produce the 15 required visualizations in `reports/figures/`, and write the EDA & outlier analysis summary.

---

## Milestone 2 — Stage 2: Data Preprocessing & Exploratory Data Analysis
- **Date:** 2026-11-28
- **Task:** Install visualization/API/boosting packages, build reproducible preprocessing and leakage-safe splitting (`src/preprocessing.py`), generate all 15 EDA visualizations (`src/eda.py`), and synthesize findings for Feature Engineering and ML.
- **Work Completed:**
  - Installed `matplotlib 3.11.2`, `seaborn 0.13.2`, `fastapi 0.165.0`, and `xgboost 3.4.1` (`catboost` wheel download stalled on network interruption; `HistGradientBoostingRegressor` and `XGBoost` cover histogram/gradient boosting cleanly).
  - Created `.gitignore` and `src/preprocessing.py` with numeric bounds validation, text/neighbourhood casing normalization (`WAPDA Town` → `Wapda Town`), missing `neighbourhood` fallback, explicit `'Unknown'` `property_type`, city-conditioned location keys (`city_location`, `city_sub_location`, `city_neighbourhood`), duplicate-group assignment, segment outlier diagnostics, and `ColumnTransformer` builders.
  - Created and ran `src/eda.py`, saving all 15 figures in `reports/figures/`.
  - Documented findings in `reports/eda_summary.md`.
- **Important Decisions:**
  - Use segment-stratified, duplicate-group-aware splitting (`4,521` train / `1,122` test, `0` overlapping duplicate groups) as the canonical split across Stages 3–5.
  - Keep all `5,643` records in the search/recommendation catalog; evaluate optional training-set extreme outlier filtering only against the untouched test set.
- **Actual Results:**
  - Verified Buy vs Rent median price gap (~168x in Lahore, ~156x in Karachi) and Karachi's ~1.7x higher median PKR/Marla with 4.9x–6.6x intra-city neighbourhood spread (`Bahria Town Karachi` 3.00M/Marla vs `DHA Phase 8` 14.62M/Marla vs `Karsaz` 19.88M/Marla).
  - Verified `96` unseen `city_location` values in the `1,122`-row test split (`103` rows = `9.18%`), proving unseen-location fallback is mandatory.
- **Issues Identified:**
  - `catboost` wheel download failed on slow/interrupted network; deferred unless justified after XGBoost/HistGradientBoosting/ExtraTrees/RandomForest benchmarks.
- **Next Steps:**
  - Proceed to **Stage 3 — Feature Engineering**: implement `src/feature_engineering.py` with hierarchical city-conditioned location encoding (smoothed out-of-fold target encoding + frequency encoding + unseen fallback), nonlinear area/room features, and leakage-free sklearn transformers.

---

## Milestone 3 — Stage 3: Feature Engineering
- **Date:** 2026-11-28
- **Task:** Design and validate inference-safe feature transformations and high-cardinality location encodings (`src/feature_engineering.py`).
- **Work Completed:**
  - Implemented `PropertyFeatureBuilder` deriving `log_size_sqft`, `sqrt_size_sqft`, `beds_missing`, `baths_missing`, `total_rooms`, `baths_per_bed`, `sqft_per_bed`, `beds_per_marla`, and city-conditioned location hierarchy keys (`city_neighbourhood`, `city_sub_location`, `city_location`).
  - Implemented `HierarchicalLocationEncoder` using out-of-fold empirical Bayes smoothed target + log-frequency encoding across `global -> city -> city_neighbourhood -> city_sub_location -> city_location` (with optional `condition_on_purpose` for unified models).
  - Implemented `build_feature_pipeline` supporting `baseline`, `engineered_ohe`, and `engineered_hybrid` feature modes.
- **Actual Results (Buy 5-Fold CV Ridge Ablation on Training Set, n=2,880):**
  - `baseline` (85 features): MAE = `67,124,481 PKR`
  - `engineered_ohe` (244 features): MAE = `23,909,457 PKR` (-64.4% error reduction via nonlinear area + granular location features)
  - `engineered_hybrid` (101 features): MAE = `24,541,959 PKR` (compact representation suitable for both trees and linear models; gracefully predicts unseen locations via neighbourhood/city fallback).
- **Next Steps:**
  - Proceed to **Stage 4 & 5 — ML Experiments, Evaluation & Selection**: build `src/evaluate.py` and `src/train.py`, compare Architectures A/B/C, raw vs log targets, 9 algorithms, hyperparameter tuning, city-purpose evaluation, unseen-location generalization, and error analysis.

---

## Milestone 4 — Stage 4–6: ML Experimentation, Evaluation, Selection & Serialization
- **Date:** 2026-11-28
- **Task:** Run reproducible ML experiments (`src/train.py`, `src/evaluate.py`), select winning architecture and models via GroupKFold CV, evaluate city-purpose & unseen-location generalization, analyze errors, and serialize final pipelines (`models/`).
- **Work Completed:**
  - Implemented `src/evaluate.py` (MAE, RMSE, R², MedianAE, city-purpose breakdown, size/price-tier error analysis, permutation feature importance) and `src/train.py`.
  - Executed 8 structured experiments logged in `reports/experiment_results.json` and documented in `docs/EXPERIMENTS.md` and `docs/MODEL_CARD.md`.
  - Serialized `models/buy_model.joblib`, `models/rent_model.joblib`, and `models/model_metadata.json`.
- **Important Decisions:**
  - Confirmed `log1p(price_pkr)` target transformation cuts MAE across all tested models (`-25%` Linear/Ridge Buy, `-20%` Linear/Ridge Rent).
  - Selected **Architecture A (Separate Buy & Rent pipelines)** over Architecture B (4 models) and Architecture C (Unified) for balanced sample depth (`2,880` Buy / `1,641` Rent), zero Buy-Rent scale interference, and cleaner deployment.
  - Selected **ExtraTreesRegressor** for both Buy and Rent strictly via lowest 5-fold GroupKFold training CV MAE (`20,932,013 PKR` Buy, `117,341 PKR` Rent) without peeking at test metrics.
  - Retained all training records (`all_train`) after outlier sensitivity tests showed filtering `>100 Marla` records hurt generalization on large estates/XGBoost/ExtraTrees Rent.
- **Actual Results (Untouched Test Set, `n=1,122`):**
  - Overall: `MAE = 11,379,054 PKR`, `RMSE = 35,755,693 PKR`, `R² = 0.8968`, `MedAE = 1,856,129 PKR` (vs Dummy `MAE = 38.33M`, `R² = 0.069`).
  - Segment Breakdown:
    - Lahore Buy (`n=415`): `MAE = 13.38M`, `R² = 0.7989`, `MedAE = 5.47M`
    - Karachi Buy (`n=304`): `MAE = 23.59M`, `R² = 0.8884`, `MedAE = 6.68M`
    - Lahore Rent (`n=198`): `MAE = 84.4K`, `R² = 0.6481`, `MedAE = 40.9K`
    - Karachi Rent (`n=205`): `MAE = 125.5K`, `R² = 0.7999`, `MedAE = 57.3K`
- **Issues Identified:**
  - `Lahore Rent` R² (`0.6481`) is constrained by commercial-office `2–4 Kanal` rentals mixed into the `House` category.
  - Ultra-luxury mansions (`>20.5 Marla`) are systematically underpredicted because designer finishes and corner/park premiums are absent from tabular columns.
- **Next Steps:**
  - Proceed to **Stage 6/7 — Inference Module & FastAPI Backend**: build `src/inference.py`, `backend/config.py`, `backend/schemas.py`, `backend/services.py`, and `backend/main.py` with model loading on startup, budget search & explainable recommendation ranking, comparable listings, and strict Pydantic validation.

---

## Milestone 5 — Stage 7–10: FastAPI Backend, Frontend, Integration, Testing & Documentation
- **Date:** 2026-11-28
- **Task:** Build inference engine (`src/inference.py`), modular FastAPI backend (`backend/`), responsive Tailwind frontend (`frontend/`), visual architecture (`docs/ARCHITECTURE.html`), automated Pytest suite (`tests/`), and `README.md`.
- **Work Completed:**
  - Implemented `src/inference.py` with area unit conversion (`272.25 sq.ft/marla`), Lakh/Crore formatting, empirical uncertainty bands, and `ModelUnavailableError` handling.
  - Built `backend/{config,schemas,services,main}.py` with `/health`, `/metadata`, `/locations`, `/listings/showcase`, `/search`, `/predict`, `/properties/{listing_id}`, and `/recommendations`, preloading models and dataset on startup.
  - Built responsive Tailwind CSS frontend (`index.html`, `search.html`, `predict.html`, `property.html`, `css/styles.css`, `js/{api,home,search,predict,property}.js`) with dynamic location dropdowns, loading states, relaxation hints, and honest historical-snapshot placeholders.
  - Created `docs/ARCHITECTURE.html` and `README.md`.
  - Created Pytest suites `tests/test_data_and_ml.py`, `tests/test_api.py`, and `tests/test_frontend.py`.
- **Actual Results:**
  - Verified all FastAPI endpoints and automated test suites via `pytest -v`.
- **Next Steps:**
  - Ready for final classroom demonstration (`uvicorn backend.main:app --host 127.0.0.1 --port 8000`).
