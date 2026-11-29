# Stage 1 — Data Quality Report

**Project:** PropertyAI — AI-Powered Real Estate Price Prediction & Intelligent Property Recommendation Platform  
**Dataset:** `property_dataset_lahore_karachi.csv` (Source: `zameen.com`)  
**Audit Date:** 2026-11-27  
**Audit Script:** `src/data_audit.py`

---

## 1. Executive Summary

An independent audit of `property_dataset_lahore_karachi.csv` verified **5,643 records** across **20 columns** covering residential (and occasional semi-commercial) listings in **Lahore** and **Karachi** across **Buy** and **Rent** purposes.

The dataset is **suitable for both Property Search/Recommendation (Feature A) and ML Price Prediction (Feature B)**, provided several critical structural realities are engineered into the pipeline:
1. **Extreme scale divergence between Buy and Rent targets (~150x–170x)** requires either separate Buy/Rent models, city-purpose models, or log-target modeling evaluated rigorously per segment.
2. **Cross-city location name collisions** (7 exact `location` strings and 5 `neighbourhood` strings shared between Lahore and Karachi, such as `DHA Phase 6, DHA Defence`) require city-conditioned location encoding (`city + location`).
3. **High location cardinality & sparsity** (988 unique locations, 473 appearing only once) require unknown-safe encoding and hierarchical fallback (`location -> sub_location -> neighbourhood -> city`).
4. **103 extra near-duplicate listings** (182 rows sharing identical core listing attributes) and **1 duplicate `source_url`** require group-aware splitting or deduplication before train/test splitting to prevent data leakage.
5. **Commercial/industrial outliers & non-house records** (~41 missing `property_type` rows containing apartments/portions, plus ~221 titles mentioning `commercial`, and 7 listings `>100 Marla`) require justified outlier investigation without blindly deleting valid luxury homes.

---

## 2. Dataset Dimensions & Schema

- **Total Rows:** 5,643
- **Total Columns:** 20
- **Empty / Whitespace-only Strings:** 0 across all text columns
- **Leading/Trailing Whitespace Issues:** 0

| # | Column | Dtype | Missing | Missing % | Unique | Role in PropertyAI |
|---:|---|---|---:|---:|---:|---|
| 1 | `listing_id` | `int64` | 0 | 0.00% | 5,643 | Identifier only (not an ML feature) |
| 2 | `city` | `str` | 0 | 0.00% | 2 | Core feature & search filter |
| 3 | `price` | `str` | 0 | 0.00% | 695 | Display only (derived text of `price_pkr`; never ML input) |
| 4 | `price_pkr` | `int64` | 0 | 0.00% | 686 | **Prediction target** & budget filter |
| 5 | `location` | `str` | 0 | 0.00% | 988 | Granular location feature & search filter |
| 6 | `neighbourhood` | `str` | 73 | 1.29% | 253 | Mid-level location hierarchy feature |
| 7 | `sub_location` | `str` | 0 | 0.00% | 883 | Sub-area location feature |
| 8 | `beds` | `float64` | 127 | 2.25% | 11 | Numerical feature & search filter |
| 9 | `baths` | `float64` | 170 | 3.01% | 9 | Numerical feature & search filter |
| 10 | `size` | `str` | 0 | 0.00% | 238 | Display string (Marla / Kanal / Sq. Yd.) |
| 11 | `size_marla` | `float64` | 0 | 0.00% | 230 | Area in Marla (272.25 sq.ft/marla) |
| 12 | `size_sqft` | `float64` | 0 | 0.00% | 236 | **Canonical area feature** (exact Sq. Ft.) |
| 13 | `title` | `str` | 0 | 0.00% | 5,141 | Display & optional text analysis (excluded from baseline) |
| 14 | `purpose` | `str` | 0 | 0.00% | 2 | Core segment (`Buy` / `Rent`) |
| 15 | `property_type` | `str` | 41 | 0.73% | 1 | `House` (5,602) or Missing (41) |
| 16 | `category` | `str` | 0 | 0.00% | 4 | Scrape category (`Houses_Property`, `Rentals_Houses_Property`, `Homes`, `Rentals`) |
| 17 | `added` | `str` | 0 | 0.00% | 187 | Relative scrape age (excluded from ML features) |
| 18 | `source_url` | `str` | 0 | 0.00% | 5,642 | Reference link only (excluded from ML features) |
| 19 | `source_site` | `str` | 0 | 0.00% | 1 | Constant `zameen.com` (excluded from ML features) |
| 20 | `scraped_at` | `str` | 0 | 0.00% | 56 | Scrape timestamp window (excluded from ML features) |

---

## 3. Segment, Category & Property Type Distributions

### 3.1 City × Purpose Distribution

| City | Buy | Rent | Total | Share |
|---|---:|---:|---:|---:|
| **Lahore** | 2,061 | 1,006 | 3,067 | 54.35% |
| **Karachi** | 1,538 | 1,038 | 2,576 | 45.65% |
| **Total** | **3,599** | **2,044** | **5,643** | **100.00%** |

### 3.2 Property Type Distribution

| Property Type | Count | Share | Notes |
|---|---:|---:|---|
| `House` | 5,602 | 99.27% | All `Houses_Property` and `Rentals_Houses_Property` rows |
| Missing (`NaN`) | 41 | 0.73% | 27 in `Homes` (Buy), 14 in `Rentals` (Rent) |

- **Missing `property_type` by segment:** Karachi Buy = 22, Lahore Buy = 5, Lahore Rent = 14, Karachi Rent = 0.
- **Title inspection of the 41 missing rows:** Titles include apartments/flats (e.g., *Gold Crest Apartments*, *Emaar Oceanfront*, *Coral Tower*, *Reef Tower*), upper/lower portions (*Upper Portion*, *Lower Portion*), and houses/bungalows.
- **Platform Scope Decision:** PropertyAI must strictly advertise support for **Houses** (99.27% of data) and must **not** advertise Apartments, Plots, or Commercial properties as supported categories. Missing `property_type` should be labeled explicitly as `Unknown` (not blindly imputed as `House`).

### 3.3 Category × Purpose Consistency

| Category | Buy | Rent | Total | Consistency |
|---|---:|---:|---:|---|
| `Houses_Property` | 3,526 | 0 | 3,526 | 100% Buy |
| `Homes` | 73 | 0 | 73 | 100% Buy |
| `Rentals_Houses_Property` | 0 | 2,019 | 2,019 | 100% Rent |
| `Rentals` | 0 | 25 | 25 | 100% Rent |
| **Total** | **3,599** | **2,044** | **5,643** | **100% Consistent** |

---

## 4. Missing Values & Duplicate Investigation

### 4.1 Missing Values by Segment

| Segment | `neighbourhood` | `beds` | `baths` | `property_type` |
|---|---:|---:|---:|---:|
| Karachi Buy (n=1,538) | 0 | 38 | 51 | 22 |
| Karachi Rent (n=1,038) | 1 | 60 | 81 | 0 |
| Lahore Buy (n=2,061) | 72 | 19 | 31 | 5 |
| Lahore Rent (n=1,006) | 0 | 10 | 7 | 14 |
| **Total (n=5,643)** | **73 (1.29%)** | **127 (2.25%)** | **170 (3.01%)** | **41 (0.73%)** |

- **Co-missingness:** 118 rows are missing both `beds` and `baths` simultaneously.
- **Missing `neighbourhood` cause:** 100% of the 73 missing `neighbourhood` rows have a single-part `location` string (no comma separator, e.g., `Central Park Housing Scheme`, `Sabzazar Scheme`). These can either be filled from `sub_location` / `"Unspecified"` or handled explicitly without dropping records.

### 4.2 Duplicate Investigation

| Check | Count | Finding |
|---|---:|---|
| Exact full-row duplicates | 0 | No identical 20-column rows |
| Duplicate `listing_id` | 0 | All 5,643 IDs are unique |
| Duplicate `source_url` | 1 extra (2 rows) | `listing_id` `54943569` & `54901881` (Lahore Buy, 70M PKR, 20 Marla, `DHA Phase 1 - Block J, DHA Phase 1`) |
| Near-duplicate content* | 103 extra (182 rows) | Identical `city, purpose, price_pkr, location, neighbourhood, sub_location, beds, baths, size_sqft, title` with different `listing_id`s |

**Leakage Risk:** Having 103 extra near-duplicate listings with different `listing_id`s means a naive random train/test split can place identical properties in both train and test sets, artificially inflating validation and test metrics. Stage 2 must evaluate group-aware splitting (or deduplication for evaluation) to ensure leakage-free generalization estimates.

---

## 5. Price, Area & Feature Consistency Checks

### 5.1 Price Validation (`price_pkr` vs `price`)

- `price_pkr` is `int64` with **0 missing**, **0 non-positive values**, and **0 discrepancies (>1%)** against parsed `price` text strings (`PKR X Thousand/Lakh/Crore/Arab`).
- **Extreme scale separation across segments:**

| Segment | n | Min (PKR) | Median (PKR) | Mean (PKR) | P95 (PKR) | Max (PKR) | Median Price / Marla |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Lahore Buy** | 2,061 | 2,500,000 | 40,000,000 | 63,328,239 | 170,000,000 | 990,000,000 | 4,600,000 |
| **Karachi Buy** | 1,538 | 5,300,000 | 70,000,000 | 125,137,029 | 420,000,000 | 2,000,000,000 | 7,817,425 |
| **Lahore Rent** | 1,006 | 40,000 | 237,500 | 311,612 | 700,000 | 6,500,000 | 20,000 |
| **Karachi Rent** | 1,038 | 15,000 | 450,000 | 614,606 | 1,657,500 | 5,000,000 | 33,273 |

- Notice Karachi properties have ~1.7x–1.9x higher median price per Marla than Lahore in both Buy and Rent, and substantially heavier right-tail skew (max Buy reaches PKR 2 Arab / 200 Crore).

### 5.2 Area Validation (`size`, `size_marla`, `size_sqft`)

- **City-specific raw units in `size`:** Lahore listings are recorded in `Marla` (1,959) and `Kanal` (1,108); Karachi listings are recorded 100% in `Sq. Yd.` (2,576).
- **Consistent imperial conversion:** Across all 5,643 records, `size_sqft` and `size_marla` follow `1 Marla = 272.25 sq.ft` (`1 Kanal = 20 Marla = 5,445 sq.ft`, `1 Sq. Yd. = 9 sq.ft`). Maximum discrepancy between parsed `size` text and `size_sqft` is `0.05 sq.ft` (rounding only).
- **Redundancy:** `size_marla` and `size_sqft` are exact linear transformations of each other (`size_sqft / size_marla` ranges from `271.81` to `272.73` solely from 2-decimal rounding of `size_marla`). **`size_sqft` is slightly more exact** for Karachi (since `Sq. Yd. * 9` is exact while `size_marla` is rounded to 2 decimals) and avoids redundant collinearity in linear/distance models. The UI can accept either Marla or Sq. Ft. and convert using `272.25 sq.ft/marla`.
- **Area range & extreme outliers:** Range is `1.20 Marla` (`326.7 sq.ft`) to `330.58 Marla` (`90,000 sq.ft`), median `10.0 Marla` (`2,722.5 sq.ft`). Seven listings exceed `100 Marla`, including non-residential/commercial use rentals (e.g., `31,500 sq.ft` RCC warehouse shed, `36,999 sq.ft` industrial space, `15 Kanal` school/college rental).

### 5.3 Bedrooms & Bathrooms

- `beds`: integer range `1` to `11` (median `5`, mode `5`).
- `baths`: integer range `1` to `9` (median `5`, mode `6`).
- Minor anomalies: 3 rows have `baths > beds + 2` (e.g., 1 bed / 6 baths) and 4 rows have `beds > baths + 4` (large commercial/office/school rentals).

### 5.4 Signal Strength (Preliminary Correlation Check)

| Segment | `r(size_sqft, price_pkr)` | `r(log size_sqft, log price_pkr)` | `r(beds, log price_pkr)` | `r(baths, log price_pkr)` |
|---|---:|---:|---:|---:|
| Lahore Buy | 0.8073 | **0.9011** | 0.6893 | 0.7358 |
| Lahore Rent | 0.8174 | **0.8877** | 0.7419 | 0.6941 |
| Karachi Buy | 0.8514 | 0.8311 | 0.5768 | 0.6552 |
| Karachi Rent | 0.6819 | 0.7650 | 0.6502 | 0.6929 |

Log-transforming both area and price sharply strengthens linear correlation in 3 of 4 segments and highlights why Karachi Rent (mixed portions, commercial bungalows, industrial spaces) is the noisiest segment.

---

## 6. Location Hierarchy & High-Cardinality Findings

- **Hierarchy:** `city` (2) → `neighbourhood` (253 raw / 252 normalized, 73 missing) → `sub_location` (883) → `location` (988).
- **Casing inconsistency:** 1 case duplicate found in `neighbourhood`: `'Wapda Town'` vs `'WAPDA Town'`.
- **Generic city-level neighbourhoods:** 554 Lahore rows have `neighbourhood == 'Lahore'` and 209 Karachi rows have `neighbourhood == 'Karachi'`.
- **Cross-city naming collisions:** **7 exact `location` strings** (`DHA Phase 1, DHA Defence`, `Phase 2`, `Phase 4`, `Phase 5`, `Phase 6`, `Phase 7`, `Phase 8`) and **5 `neighbourhood` strings** (`Cantt`, `DHA Defence`, `DHA Phase 5`, `DHA Phase 6`, `DHA Phase 8`) exist in **both** Lahore and Karachi.
- **Sparsity:** 473 of 988 `location` values (124 in Karachi, 349 in Lahore) have only **1 listing**, and 742 have `< 5` listings.

---

## 7. Suitability Assessment & Initial Engineering Strategy

### Suitability
**Yes — the dataset is well-suited** for building PropertyAI:
- Clean numeric targets (`price_pkr`) and exact area conversions (`272.25 sq.ft/marla`).
- Strong structural relationships (`r = 0.77–0.90` between `log(size_sqft)` and `log(price_pkr)`).
- Sufficient sample sizes across all 4 city-purpose segments (`1,006` to `2,061` records each) to train and rigorously evaluate ML models, while also serving 5,643 real listings for budget search and comparable-listing recommendations.

### Recommended Model Architecture (Hypotheses to Test in Stage 4)
Because Buy (`~10^7–10^9 PKR`) and Rent (`~10^4–10^6 PKR`) operate on completely different monetary scales and market dynamics, we will benchmark three architectures cleanly on leakage-free splits:
- **Architecture A (Primary Candidate): Separate `Buy` and `Rent` models** with `city` as a feature (3,599 Buy / 2,044 Rent), using `log1p(price_pkr)` target transformation (and comparing against raw PKR).
- **Architecture B: Separate City–Purpose models** (4 models: Lahore Buy, Lahore Rent, Karachi Buy, Karachi Rent) to test whether city-specific pricing interactions outweigh reduced sample sizes (~1,006–2,061 rows).
- **Architecture C: Unified shared model** with `purpose` and `city` features under log target transformation.

### Recommended Preprocessing Strategy
1. **Leakage & Split Control:** Identify duplicate `source_url` (1 extra) and near-duplicate content groups (103 extra rows); ensure group-aware splitting (or deduplicated modeling) so identical listings never straddle train and test sets.
2. **Categorical & Location Normalization:** Normalize whitespace/casing (e.g., `WAPDA Town` -> `Wapda Town`), construct city-qualified hierarchical keys (`city_neighbourhood`, `city_location`), and handle unseen locations via smoothed out-of-fold target/frequency encoding or `OneHotEncoder(min_frequency=..., handle_unknown='ignore')` inside `Pipeline`/`ColumnTransformer` fitted on training folds only.
3. **Missing Value Imputation:**
   - `beds` & `baths`: Evaluate segmented/area-aware or median imputation fitted strictly on training data (e.g., `SimpleImputer` / `IterativeImputer` / group median by size bucket).
   - `neighbourhood`: Fill missing (`73` rows) from `sub_location` (since `location` has no comma) or explicit `'Unknown'`.
   - `property_type`: Explicit `'Unknown'` for the 41 missing rows (do not force `'House'` since titles include apartments/portions).
4. **Area & Feature Selection:** Use `size_sqft` (plus `log_size_sqft` in linear models) rather than duplicating collinear `size_marla` & `size_sqft`; derive area-per-bed / bath-to-bed ratios cautiously after validation; exclude `listing_id`, `price`, `size`, `source_url`, `source_site`, `added`, `scraped_at` from ML inputs.
5. **Outlier Strategy:** Preserve genuine luxury bungalows (`4–8 Kanal`, `1,000–4,000 Sq. Yd.`) in search, while systematically comparing model performance with vs. without extreme non-residential/industrial outliers (e.g., `>100 Marla` warehouses/schools or commercial listings identified via audit).

### Key Limitations to Communicate Honest & Early
1. Scraped snapshot (`Nov 21–27, 2026`) from Zameen.com — listings represent historical asking prices, not verified live availability or final transaction prices.
2. Covers **Houses** in **Lahore and Karachi** only; apartments/commercial/plots are unsupported.
3. Some Rent listings (`~23` portions, `~130` commercial-keyword titles) introduce unavoidable price variance because Zameen house-rental listings occasionally mix whole houses, portions, and commercial-use bungalows without a structured column separating them.
4. High-cardinality unseen locations must fall back to neighbourhood/city-level signals, widening prediction uncertainty.
