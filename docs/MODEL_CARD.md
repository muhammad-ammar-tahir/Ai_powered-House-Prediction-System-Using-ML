# PropertyAI — Model Card

## 1. Model Overview

- **System Name:** PropertyAI Price Prediction Pipelines (`Buy` & `Rent`)
- **Architecture:** **Architecture A** — Two independent, end-to-end scikit-learn pipelines (`models/buy_model.joblib` and `models/rent_model.joblib`) wrapped in `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`.
- **Selected Algorithm:** Tuned **ExtraTreesRegressor** for both `Buy` (`n_estimators=300, max_depth=18, min_samples_leaf=2, max_features=0.6`) and `Rent` (`n_estimators=300, max_depth=14, min_samples_leaf=5, max_features=0.6`), selected strictly by lowest 5-fold GroupKFold training CV MAE.
- **Training Date:** 2026-11-28
- **Metadata File:** `models/model_metadata.json`

---

## 2. Training Dataset & Splitting

- **Source:** `property_dataset_lahore_karachi.csv` (`5,643` residential listings scraped from Zameen.com between `2026-11-21` and `2026-11-27`).
- **Train / Test Split:** `4,521` train (`2,880` Buy, `1,641` Rent) / `1,122` untouched test (`719` Buy, `403` Rent), created via segment-stratified `GroupShuffleSplit` on `dedup_group_id` (**0 duplicate/near-duplicate leakage** between train and test).

---

## 3. Intended Use & Scope

- **Intended Use:** Provide an indicative PKR asking-price estimate (with Lakh/Crore formatting, empirical uncertainty ranges, and actual comparable listings) for **Houses** for **Sale (Buy)** or **Monthly Rent** in **Lahore** and **Karachi**.
- **Out-of-Scope Uses:**
  - Not a formal bank appraisal, legal valuation, or guaranteed market price.
  - Does **not** support apartments/flats, commercial plazas, industrial warehouses, agricultural land, or cities outside Lahore and Karachi.

---

## 4. Input Features & Preprocessing

Accepted raw prediction inputs (matching customer-known attributes only):
- `city` (`Lahore` or `Karachi`)
- `purpose` (`Buy` or `Rent`)
- `location` (granular society/block string)
- `neighbourhood` (society/town)
- `sub_location` (phase/sector/block)
- `beds` (integer; median-imputed inside pipeline if missing)
- `baths` (integer; median-imputed inside pipeline if missing)
- `size_sqft` (area in sq.ft; `1 Marla = 272.25 sq.ft`, `1 Kanal = 5,445 sq.ft`)
- `property_type` (`House` or `Unknown`)

**Internal Pipeline Transformations (saved inside `.joblib`):**
1. Deterministic normalization (`PropertyFeatureBuilder`): `log_size_sqft`, `sqrt_size_sqft`, `total_rooms`, `baths_per_bed`, `sqft_per_bed`, `beds_per_marla`, missingness indicators, and city-qualified location keys (`city_neighbourhood`, `city_sub_location`, `city_location`).
2. `HierarchicalLocationEncoder`: Empirical Bayes smoothed out-of-fold target & frequency encoding with hierarchical fallback (`city_location -> city_sub_location -> city_neighbourhood -> city -> global prior`) so unseen locations never crash inference.
3. Low-cardinality `OneHotEncoder(handle_unknown="infrequent_if_exist")` on `city`, `property_type`, and frequent `city_neighbourhood` values.

**Top Feature Importances (Permutation MAE Increase on Test Set):**
- **Buy:** `size_sqft` (+35.7M PKR), `city` (+18.2M), `location` (+5.4M), `neighbourhood` (+4.8M), `sub_location` (+3.4M), `baths` (+2.0M), `beds` (+1.6M).
- **Rent:** `size_sqft` (+109.0K PKR), `city` (+60.0K), `beds` (+23.5K), `location` (+19.5K), `neighbourhood` (+13.7K), `sub_location` (+10.4K), `baths` (+5.4K).

---

## 5. Actual Evaluation Performance (Untouched Test Set, `n = 1,122`)

### Aggregate Performance
- **Overall (`n=1,122`):** `MAE = 11,379,054 PKR`, `RMSE = 35,755,693 PKR`, `R² = 0.8968`, `MedianAE = 1,856,129 PKR`
- **Buy Model (`n=719`):** `MAE = 17,697,983 PKR`, `RMSE = 44,665,765 PKR`, `R² = 0.8806`, `MedianAE = 5,860,431 PKR`
- **Rent Model (`n=403`):** `MAE = 105,331 PKR`, `RMSE = 198,737 PKR`, `R² = 0.7835`, `MedianAE = 49,355 PKR`

### Performance by City & Purpose

| Segment | Test n | MAE (PKR) | RMSE (PKR) | R² | Median AE (PKR) | Empirical Median / P75 Rel. Error |
|---|---:|---:|---:|---:|---:|---|
| **Lahore Buy** | 415 | 13,378,826 | 29,779,088 | 0.7989 | 5,474,588 | 14.0% / 25.2% |
| **Karachi Buy** | 304 | 23,594,202 | 59,227,689 | 0.8884 | 6,678,178 | 10.4% / 21.2% |
| **Lahore Rent** | 198 | 84,438 | 173,584 | 0.6481 | 40,936 | 15.2% / 29.7% |
| **Karachi Rent** | 205 | 125,511 | 220,321 | 0.7999 | 57,264 | 15.1% / 32.0% |

---

## 6. Error Analysis, Limitations & Biases

1. **Right-Tail Underprediction on Luxury Estates (`>20.5 Marla` / `>1 Kanal`):** Properties under `10.5 Marla` achieve `10.7%–14.5%` median percentage error, whereas mega-mansions (`>20.5 Marla`, up to `PKR 2 Arab`) show `19.2%–22.4%` median percentage error and systematic underprediction (`-4.65 Crore` mean bias in `>20.5 Marla` Buy) because construction luxury, swimming pools, corner/park facing, and designer interiors are not captured in structured tabular columns.
2. **Commercial/Office/Portion Noise in Rent:** `Lahore Rent` shows lower `R²` (`0.6481`) primarily due to commercial-use `2–4 Kanal` Gulberg/Garden Town office rentals (`15–25 Lakh/mo` actual vs `7.5–12.8 Lakh/mo` predicted) and occasional single-portion rentals mixed inside the `House` category.
3. **Geographical Coverage Bias:** High-volume areas (`DHA Defence`, `Bahria Town`) have dense training support, whereas rare/unseen neighbourhoods fall back to city-level priors (`R²` drops to `0.487` Buy / `0.369` Rent when an entire neighbourhood is unseen).
4. **Asking-Price & Temporal Bias:** Data reflects **listing asking prices** from a single week in November 2026 (`zameen.com`), which typically sit above negotiated closing prices and do not account for future inflation or market shifts.

---

## 7. Responsible Interpretation

Every prediction returned by PropertyAI must be presented alongside:
- An explicit disclaimer that the value is a **statistical estimate based on historical Zameen.com asking prices**, not a guaranteed valuation.
- Empirical segment uncertainty bounds (`P50` / `P75` typical error band) rather than fake confidence percentages.
- **Actual comparable listings** from the same city and purpose so the user can inspect real market evidence directly.
