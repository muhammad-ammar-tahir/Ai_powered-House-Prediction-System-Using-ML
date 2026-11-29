# Stage 2 — Exploratory Data Analysis (EDA) Summary

**Project:** PropertyAI  
**Script:** `src/eda.py` | **Preprocessing:** `src/preprocessing.py`  
**Figures Directory:** `reports/figures/` (15 charts)

---

## 1. Segment Overview (All 4 Markets)

| Market Segment | Records | Median Price (PKR) | Price IQR (PKR) | Median Area (Marla) | Median PKR / Marla |
|---|---:|---:|---:|---:|---:|
| **Lahore Buy** | 2,061 | 40,000,000 (4.00 Cr) | 53,000,000 | 10.0 | 4,600,169 |
| **Karachi Buy** | 1,538 | 70,000,000 (7.00 Cr) | 125,500,000 | 9.9 | 7,814,583 |
| **Lahore Rent** | 1,006 | 237,500 (2.38 L) | 270,000 | 10.0 | 20,000 |
| **Karachi Rent** | 1,038 | 450,000 (4.50 L) | 547,500 | 16.5 | 33,275 |

**Key Macro Discoveries:**
1. **150x–189x Buy vs. Rent Scale Gap:** Median Buy prices (`4.0–7.0 Crore`) are ~168x (Lahore) and ~156x (Karachi) higher than median monthly Rent prices (`2.38–4.50 Lakh`).
2. **Karachi Premium & Dispersion:** Karachi commands ~`1.70x` (Buy) and ~`1.66x` (Rent) higher median price per Marla than Lahore, and exhibits dramatically wider dispersion (Buy IQR `125.5M` vs Lahore `53.0M`), driven by huge intra-city contrast between `Bahria Town Karachi` (`~3.00M/Marla`) and `DHA` / `Karsaz` (`~12.9M–19.9M/Marla`).
3. **Larger Karachi Rental Footprint:** Median rental property size in Karachi (`16.5 Marla`, ~`4,492 sq.ft` / `~500 Sq. Yd.`) is substantially larger than in Lahore (`10.0 Marla`, `2,722.5 sq.ft`).

---

## 2. Interpretations of the 15 Visualizations

1. **`01_city_distribution.png` — Property Distribution by City:** Lahore represents `54.4%` (`3,067`) and Karachi represents `45.6%` (`2,576`) of the `5,643` listings — a well-balanced two-city sample.
2. **`02_purpose_distribution.png` — Property Distribution by Purpose:** `Buy` listings (`3,599`, `63.8%`) outnumber `Rent` listings (`2,044`, `36.2%`), providing strong sample depth for both transaction modes.
3. **`03_buy_vs_rent_by_city.png` — Buy vs. Rent Counts by City:** Lahore is more Buy-heavy (`2,061` Buy vs `1,006` Rent, 2.05:1), whereas Karachi is more evenly split (`1,538` Buy vs `1,038` Rent, 1.48:1).
4. **`04_price_distribution.png` — Price Distribution (Raw PKR):** Even after separating Buy and Rent and clipping above the 98th percentile, both distributions remain heavily right-skewed with long luxury tails, making raw-target linear regression sensitive to extreme mansions.
5. **`05_log_price_distribution.png` — Log10 Price Distribution Across Segments:** Log-transformation turns all four highly skewed segments into well-behaved, nearly unimodal/bell-shaped distributions separated cleanly into Rent (`log10` ~ `4.5–6.2`) and Buy (`log10` ~ `7.0–8.7`).
6. **`06_size_distribution.png` — Property Size Distribution:** Lahore sizes cluster tightly around standard Pakistani plot increments (`5 Marla`, `10 Marla`, `1 Kanal / 20 Marla`), whereas Karachi (`Sq. Yd.`) spans a wider continuum (`120–1,000+ Sq. Yd.`) with a noticeably higher median rental area (`16.5 Marla`).
7. **`07_price_vs_area.png` — Price vs. Area (Log-Log):** Area alone exhibits strong positive log-linear scaling (`r = 0.90` Lahore Buy, `0.89` Lahore Rent, `0.83` Karachi Buy, `0.77` Karachi Rent), with Karachi showing steeper vertical spread at fixed area due to extreme neighbourhood price stratification.
8. **`08_price_vs_bedrooms.png` — Price vs. Bedrooms:** Median price climbs monotonically from 1 to ~7 bedrooms in both cities before plateauing/widening at `8–11` bedrooms where commercial-use bungalows and multi-unit rentals appear.
9. **`09_price_vs_bathrooms.png` — Price vs. Bathrooms:** Bathrooms track price upward similarly (`1–7` baths), reinforcing room-count capacity as a secondary structural signal alongside area.
10. **`10_lahore_vs_karachi_price.png` — Lahore vs. Karachi Price Comparison:** Karachi's median price exceeds Lahore's across both Buy (`7.0Cr` vs `4.0Cr`) and Rent (`4.5L` vs `2.38L`), with wider lower and upper tails in Karachi.
11. **`11_top_locations_price.png` — Location-wise Price Distribution (Top 10 Neighbourhoods):** In Lahore Buy (`n >= 10`), top neighbourhoods range ~`2.0x` (`Bahria Town` `3.05M/M` vs `Lake City` `6.25M/M`), while Karachi Buy varies **`4.9x–6.6x`** (`Bahria Town Karachi` `3.00M/M` vs `DHA Phase 8` `14.62M/M` and `Navy Housing Scheme Karsaz` `19.88M/M`). Location encoding is therefore indispensable, especially for Karachi.
12. **`12_price_by_purpose.png` — Price Distribution by Purpose:** Confirms zero scale overlap between typical Buy (`10^7–10^9`) and Rent (`10^4–10^6`) targets, validating separate modeling or strict log-scale handling.
13. **`13_correlation_heatmap.png` — Numerical Correlation Heatmap:** In Buy, `log_sqft` correlates strongly with `log_price` (`r = 0.84` pooled across cities) and `baths`/`beds` correlate `r = 0.65–0.69`. In Rent, `log_sqft` correlates `r = 0.84` with `log_price`, while raw linear `size_sqft` vs `price_pkr` is weaker (`0.61`) due to extreme rental outliers.
14. **`14_outlier_investigation.png` — Outlier Investigation:** Highlights `7` extreme area records (`>100 Marla`, including `31,500–36,999 sq.ft` industrial warehouses and `15 Kanal` school rentals) and `280` commercial/industrial-keyword listings (`4.96%`). Only `2` rows (`0.04%`) fall outside conservative segment `log(price)` `2.0 * IQR` fences, and `53` rows (`0.94%`) outside `log(price_per_marla)` `2.0 * IQR` fences.
15. **`15_price_per_marla_analysis.png` — Price per Marla Analysis:** Reveals bimodal/multimodal density in Karachi Buy (`~3–4M/M` Bahria Town Karachi peak vs `~10–15M/M` DHA/Clifton peak), whereas Lahore Buy is sharply concentrated around `3.5–6.0M/M`.

---

## 3. Leakage-Safe Split & Preprocessing Verification

Using `split_train_test_group_aware(test_size=0.2, random_state=42)` in `src/preprocessing.py`:
- **Train / Test Split:** `4,521` train rows (`80.1%`) / `1,122` test rows (`19.9%`).
- **Segment Stratification in Test:** Lahore Buy `415`, Karachi Buy `304`, Karachi Rent `205`, Lahore Rent `198`.
- **Duplicate-Group Leakage:** **`0` overlapping groups** between train and test.
- **Unseen Test Locations:** `96` `city_location` values (`103 / 1,122 = 9.18%` of test rows) do not appear in the training split — confirming that unseen-location fallback (`city_location -> city_neighbourhood -> city`) and frequency/target-encoding smoothing are mandatory for real-world generalization.

---

## 4. Implications for Stage 3 (Feature Engineering) & Stage 4 (ML)

1. **Target Transformation:** Predict `log1p(price_pkr)` (and compare empirically against raw `price_pkr` in Stage 4), evaluating all final metrics in original PKR (`MAE`, `RMSE`, `R²`, `MedianAE`).
2. **Hierarchical City-Conditioned Location Features:** Because Karachi Buy spans a 6x Price/Marla range across neighbourhoods and `9.18%` of test rows have unseen fine-grained `location` strings, Stage 3 should construct hierarchical city-qualified features (`city_location`, `city_sub_location`, `city_neighbourhood`) and test out-of-fold smoothed target encoding + frequency encoding + `OneHotEncoder(min_frequency=...)` inside training folds only.
3. **Area & Structural Ratios:** Include `log_size_sqft` alongside `size_sqft`, `beds`, `baths`, `sqft_per_bed`, `baths_per_bed`, and `size_unit_regime` (Marla/Kanal vs Sq.Yd. or city-level size tiers), while strictly preventing any target leakage.
4. **Outlier Sensitivity Experiment:** Test Stage 4 models both on all training records and with justified extreme-outlier filtering (e.g., `size_marla > 100` industrial/school outliers) evaluated fairly on the **unfiltered, untouched test set** (and reported transparently).
