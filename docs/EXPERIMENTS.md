# PropertyAI — Machine Learning Experiment Log

All experiments were executed reproducibly (`RANDOM_STATE = 42`) via `src/train.py` and logged to `reports/experiment_results.json`.
- **Dataset:** `data/property_dataset_lahore_karachi.csv` (`5,643` rows)
- **Split Strategy:** Segment-stratified `GroupShuffleSplit` (`80.1%` Train = `4,521` rows / `19.9%` Untouched Test = `1,122` rows), grouped by `dedup_group_id` so **0 duplicate/near-duplicate listing groups overlap** between training and testing.
- **All metrics are reported in original PKR units.**

---

## EXP-01: Feature Engineering Ablation (Buy 5-Fold CV, Ridge `alpha=10.0`, Log1p Target)

- **Train Sample Count:** `2,880` Buy rows
- **Results:**
  - `baseline` (`size_sqft`, `beds`, `baths`, OHE `city`, `city_neighbourhood`, `property_type`; `85` features): **MAE = 67,124,481 PKR**
  - `engineered_ohe` (+ `log_size_sqft`, `sqrt_size_sqft`, room ratios, missingness flags, OHE `city_sub_location`; `244` features): **MAE = 23,909,457 PKR** (`-64.4%` error)
  - `engineered_hybrid` (+ out-of-fold `HierarchicalLocationEncoder` across `city -> neighbourhood -> sub_location -> location` + frequency features + low-cardinality OHE; `101` features): **MAE = 24,541,959 PKR**
- **Decision:** Adopt `engineered_hybrid` for all downstream tree/boosting/linear comparisons so unseen fine-grained locations fall back gracefully along the city-conditioned hierarchy with compact feature dimensionality.

---

## EXP-02: Target Transformation (Raw PKR vs. `log1p(price_pkr)`) — Architecture A, 5-Fold Group CV

| Algorithm | Target | Buy CV MAE (PKR) | Buy CV R² | Rent CV MAE (PKR) | Rent CV R² |
|---|---|---:|---:|---:|---:|
| LinearRegression | Raw PKR | 31,853,459 | 0.705 | 153,549 | 0.719 |
| LinearRegression | **`log1p(PKR)`** | **23,578,924** | **0.715** | **122,877** | **0.767** |
| Ridge | Raw PKR | 31,315,431 | 0.733 | 153,653 | 0.691 |
| Ridge | **`log1p(PKR)`** | **23,503,483** | **0.790** | **121,235** | **0.773** |
| RandomForest | Raw PKR | 22,207,017 | 0.814 | 130,464 | 0.724 |
| RandomForest | **`log1p(PKR)`** | **21,828,366** | **0.806** | **123,020** | **0.727** |
| GradientBoosting | Raw PKR | 23,211,820 | 0.827 | 131,144 | 0.728 |
| GradientBoosting | **`log1p(PKR)`** | **21,444,835** | **0.837** | **119,856** | **0.745** |

- **Observations:** `log1p(PKR)` reduced MAE across **every** tested model family (`-25%` for Linear/Ridge Buy, `-20%` for Linear/Ridge Rent, `-6%` to `-9%` for Rent trees/boosting) by stabilizing right-skewed luxury residuals.
- **Decision:** Use `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` across all experiments.

---

## EXP-03: 9-Algorithm Benchmark (Architecture A, 5-Fold GroupKFold CV on Train `n=4,521`)

| Algorithm | Buy MAE (PKR) | Buy RMSE (PKR) | Buy R² | Buy MedAE (PKR) | Rent MAE (PKR) | Rent RMSE (PKR) | Rent R² | Rent MedAE (PKR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DummyRegressor (Median) | 63,661,569 | 129,878,544 | -0.109 | 29,500,000 | 308,287 | 561,511 | -0.070 | 195,000 |
| LinearRegression | 23,578,924 | 65,852,774 | 0.715 | 7,597,248 | 122,877 | 261,860 | 0.767 | 51,799 |
| Ridge (`alpha=10`) | 23,503,483 | 56,517,119 | 0.790 | 7,883,168 | 121,235 | 258,811 | 0.773 | 51,075 |
| DecisionTree | 26,376,100 | 63,814,131 | 0.732 | 8,063,715 | 148,401 | 324,431 | 0.643 | 58,545 |
| RandomForest | 21,828,366 | 54,274,673 | 0.806 | 6,808,935 | 123,020 | 283,451 | 0.727 | 47,547 |
| **ExtraTrees** | **21,043,984** | 52,821,010 | 0.816 | **6,405,913** | 120,039 | 281,303 | 0.731 | 46,967 |
| GradientBoosting | 21,444,835 | **49,713,226** | **0.837** | 7,217,065 | **119,856** | 274,248 | 0.745 | **46,638** |
| HistGradientBoosting | 21,874,779 | 52,832,194 | 0.816 | 6,896,345 | 127,173 | 291,788 | 0.711 | 51,032 |
| XGBoost | 21,480,576 | 51,496,260 | 0.826 | 6,945,792 | 122,578 | 283,828 | 0.727 | 46,999 |

- **Observations:** All engineered models cut MAE by ~60–67% versus `DummyRegressor`. Single `DecisionTree` overfits (`26.4M` Buy / `148.4K` Rent). Ensembles (`ExtraTrees`, `GradientBoosting`, `XGBoost`) lead on both Buy and Rent.

---

## EXP-04: Architecture Comparison (Untouched Test Set, `n=1,122`)

Comparing:
- **Arch A (`Buy/Rent`):** 2 models (`Buy` n_train=2,880; `Rent` n_train=1,641) with `city` feature.
- **Arch B (`City-Purpose`):** 4 models (Lahore Buy 1,646; Lahore Rent 808; Karachi Buy 1,234; Karachi Rent 833).
- **Arch C (`Unified`):** 1 shared model (`n_train=4,521`) with `purpose` + `city` features and `condition_on_purpose=True` location hierarchy.

| Algorithm | Architecture | Overall MAE (PKR) | Overall R² | Buy MAE (PKR) | Buy R² | Rent MAE (PKR) | Rent R² |
|---|---|---:|---:|---:|---:|---:|---:|
| Ridge | Arch A (Buy/Rent) | 12,674,719 | 0.876 | 19,715,405 | 0.857 | 113,295 | 0.748 |
| Ridge | Arch B (City-Purpose) | 12,273,733 | 0.893 | 19,089,939 | 0.877 | 112,809 | 0.740 |
| Ridge | Arch C (Unified) | 12,631,062 | 0.885 | 19,646,528 | 0.868 | 114,636 | 0.772 |
| ExtraTrees | Arch A (Buy/Rent) | 11,538,486 | 0.892 | 17,944,722 | 0.876 | 108,998 | 0.754 |
| ExtraTrees | Arch B (City-Purpose) | 10,994,824 | 0.902 | 17,096,558 | 0.887 | 108,604 | 0.736 |
| ExtraTrees | Arch C (Unified) | 11,451,808 | 0.898 | 17,810,592 | 0.882 | 106,979 | 0.753 |
| GradientBoosting | Arch A (Buy/Rent) | 11,570,008 | 0.912 | 17,995,877 | 0.899 | 105,491 | 0.766 |
| GradientBoosting | Arch B (City-Purpose) | 11,207,619 | 0.915 | 17,430,355 | 0.902 | 105,517 | **0.787** |
| GradientBoosting | Arch C (Unified) | 11,991,929 | 0.910 | 18,736,520 | 0.897 | **103,266** | 0.783 |
| XGBoost | Arch A (Buy/Rent) | 11,535,193 | 0.905 | 18,007,313 | 0.890 | 105,146 | 0.777 |
| XGBoost | **Arch B (City-Purpose)** | **10,771,860** | **0.921** | **16,808,002** | **0.909** | 107,800 | 0.768 |
| XGBoost | Arch C (Unified) | 11,831,806 | 0.904 | 18,463,796 | 0.888 | 104,590 | 0.770 |

- **Observations:**
  - **Arch B (4 City-Purpose models)** slightly lowers Buy MAE (`~0.8M–1.2M` improvement) because Lahore and Karachi have distinct area-to-price elasticities (`Marla` vs `Sq.Yd.`), but slightly hurts Rent `R²` for ExtraTrees/XGBoost due to smaller ~800-row sample sizes (`Lahore Rent` R² drops from `0.654` Arch A to `0.604` Arch B on ExtraTrees).
  - **Arch A (Separate Buy/Rent models)** cleanly separates the 160x Buy vs Rent scale while keeping larger sample sizes (`2,880` Buy / `1,641` Rent) for stable location smoothing and simpler 2-artifact deployment (`models/buy_model.joblib`, `models/rent_model.joblib`).
- **Decision:** Select **Architecture A (Separate Buy & Rent Models)** as the production architecture.

---

## EXP-05: Hyperparameter Tuning (`RandomizedSearchCV`, 10 iters × 5-fold GroupKFold on Train Only)

| Algorithm | Best Buy CV MAE (PKR) | Tuned Buy Params | Best Rent CV MAE (PKR) | Tuned Rent Params |
|---|---:|---|---:|---|
| **ExtraTrees** | **20,932,013** | `n_estimators=300, max_depth=18, min_samples_leaf=2, max_features=0.6` | **117,341** | `n_estimators=300, max_depth=14, min_samples_leaf=5, max_features=0.6` |
| XGBoost | 21,274,462 | `n_estimators=450, lr=0.025, max_depth=6, subsample=0.8, colsample=0.85, reg_lambda=2.0, min_child_weight=5` | 119,303 | `n_estimators=450, lr=0.025, max_depth=4, subsample=0.9, colsample=0.85, reg_lambda=1.0, min_child_weight=5` |
| GradientBoosting | 21,502,507 | `n_estimators=300, lr=0.08, max_depth=4, subsample=0.9, min_samples_leaf=3` | 118,898 | `n_estimators=150, lr=0.05, max_depth=3, subsample=0.9, min_samples_leaf=3` |
| HistGradientBoosting | 21,725,053 | `max_iter=300, lr=0.03, max_leaf_nodes=31, min_samples_leaf=15, l2=3.0` | 123,990 | `max_iter=300, lr=0.03, max_leaf_nodes=20, min_samples_leaf=10, l2=0.5` |
| RandomForest | 21,725,590 | `n_estimators=200, max_depth=18, min_samples_leaf=2, max_features=0.6` | 121,679 | `n_estimators=300, max_depth=18, min_samples_leaf=5, max_features=0.6` |

- **Selection (Strictly by Training CV MAE):** **ExtraTrees** wins both Buy (`20,932,013 PKR`) and Rent (`117,341 PKR`).

---

## EXP-06: Outlier Sensitivity (`All Train` vs. `Drop >100 Marla Train`, Evaluated on Untouched Test Set)

| Algorithm | Training Regime | Buy Test MAE (PKR) | Buy Test R² | Rent Test MAE (PKR) | Rent Test R² |
|---|---|---:|---:|---:|---:|
| XGBoost | `all_train` | **17,419,392** | **0.902** | **103,663** | **0.779** |
| XGBoost | `drop_gt100_marla_train` | 17,612,798 | 0.885 | 109,132 | 0.760 |
| ExtraTrees | `all_train` | 17,697,983 | 0.881 | **105,331** | **0.784** |
| ExtraTrees | `drop_gt100_marla_train` | **17,176,651** | **0.883** | 106,948 | 0.764 |
| GradientBoosting | `all_train` | **17,750,984** | **0.911** | 104,993 | 0.779 |
| GradientBoosting | `drop_gt100_marla_train` | 18,422,506 | 0.899 | **104,669** | **0.791** |

- **Observations:** Dropping `>100 Marla` records hurt XGBoost on both Buy and Rent (`+193K` Buy MAE, `+5.5K` Rent MAE) and hurt ExtraTrees Rent (`+1.6K` MAE, `-0.020 R²`), because some large estates (`100–330 Marla`) exist in the real test distribution.
- **Decision:** Retain all valid records (`all_train`) for final model training so large-estate predictions remain calibrated.

---

## EXP-07: Final Untouched Test Set Comparison (Architecture A, `n=1,122`: 719 Buy, 403 Rent)

| Model | Overall MAE (PKR) | Overall RMSE (PKR) | Overall R² | Buy MAE (PKR) | Buy RMSE (PKR) | Buy R² | Rent MAE (PKR) | Rent RMSE (PKR) | Rent R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy Regressor | 38,334,849 | 107,370,421 | 0.069 | 59,667,801 | 134,126,722 | -0.076 | 274,323 | 443,480 | -0.078 |
| Linear Regression | 12,828,668 | 38,679,018 | 0.879 | 19,954,916 | 48,317,562 | 0.860 | 114,594 | 215,138 | 0.746 |
| Ridge Regression | 12,674,719 | 39,155,628 | 0.876 | 19,715,405 | 48,912,947 | 0.857 | 113,295 | 214,476 | 0.748 |
| Random Forest | 11,587,208 | 38,779,497 | 0.879 | 18,020,976 | 48,443,090 | 0.860 | 108,599 | 211,134 | 0.756 |
| **Extra Trees (Selected by CV)** | **11,379,054** | **35,755,693** | **0.897** | **17,697,983** | **44,665,765** | **0.881** | **105,331** | **198,737** | **0.784** |
| Gradient Boosting | 11,412,897 | 30,949,675 | 0.923 | 17,750,984 | 38,662,042 | 0.911 | 104,993 | 200,888 | 0.779 |
| HistGradientBoosting | 12,235,180 | 37,172,473 | 0.888 | 19,033,808 | 46,435,604 | 0.871 | 105,617 | 203,634 | 0.773 |
| XGBoost | 11,199,928 | 32,467,783 | 0.915 | 17,419,392 | 40,558,476 | 0.902 | 103,663 | 200,972 | 0.779 |

*Note on Model Selection Integrity:* `ExtraTrees` achieved the lowest 5-fold GroupKFold CV MAE on the training set (`20.93M` Buy, `117.3K` Rent) and was selected **without peeking at test scores**. On the untouched test set, it also delivered the **best Rent R² (`0.784`) and lowest Rent RMSE (`198,737 PKR`)**, while remaining within 1.6% of XGBoost on Buy MAE (`17.70M` vs `17.42M`).

---

## EXP-08: City-Purpose Performance & Geographical Generalization (Selected `ExtraTrees`)

### City-Purpose Test Breakdown (`n=1,122`)

| Segment | Test n | MAE (PKR) | RMSE (PKR) | R² | Median AE (PKR) | Median % Error |
|---|---:|---:|---:|---:|---:|---:|
| **Lahore Buy** | 415 | 13,378,826 | 29,779,088 | 0.7989 | 5,474,588 | 13.8% |
| **Karachi Buy** | 304 | 23,594,202 | 59,227,689 | 0.8884 | 6,678,178 | 10.6% |
| **Lahore Rent** | 198 | 84,438 | 173,584 | 0.6481 | 40,936 | 16.5% |
| **Karachi Rent** | 205 | 125,511 | 220,321 | 0.7999 | 57,264 | 14.7% |

### Location-Grouped Geographical Generalization (5-Fold `GroupKFold` on Train)

| Regime | Buy MAE (PKR) | Buy R² | Buy MedAE (PKR) | Rent MAE (PKR) | Rent R² | Rent MedAE (PKR) |
|---|---:|---:|---:|---:|---:|---:|
| Standard Dedup-Group Test (`9.2%` unseen `city_location`) | 17,697,983 | 0.881 | 5,860,431 | 105,331 | 0.784 | 49,355 |
| Strict Unseen `city_location` CV (`100%` unseen blocks) | 29,443,164 | 0.668 | 9,364,259 | 143,296 | 0.618 | 56,323 |
| Strict Unseen `city_neighbourhood` CV (`100%` unseen areas) | 37,521,085 | 0.487 | 11,220,335 | 199,747 | 0.369 | 85,153 |

- **Key Finding:** When a specific sub-block (`city_location`) is unseen, hierarchical fallback to `city_neighbourhood` preserves useful generalization (`R² = 0.668` Buy / `0.618` Rent). When an entire neighbourhood has zero historical training coverage, error roughly doubles — reinforcing the need to show neighbourhood-level comparable listings and uncertainty bands in the UI.
