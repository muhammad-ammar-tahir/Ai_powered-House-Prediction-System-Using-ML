"""Stage 3 Feature Engineering & Leakage-Free Sklearn Transformers.

Provides:
1. Inference-safe deterministic feature derivations (log area, nonlinear room ratios,
   missingness indicators, city-conditioned hierarchical location keys).
2. Out-of-fold Hierarchical Smoothed Target Encoder (`HierarchicalLocationEncoder`)
   that uses empirical Bayes shrinkage along:
       city_location -> city_sub_location -> city_neighbourhood -> city -> global prior
   so unseen or rare locations gracefully fall back to neighbourhood/city signals
   without target leakage.
3. Frequency Encoder (`FrequencyEncoder`) fitted strictly on training data.
4. Feature-set builders (`build_feature_pipeline`) supporting both OneHot baseline
   and engineered hierarchical representations across linear, tree, and boosting models.
   
"""

from __future__ import annotations

from typing import Iterable, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import SQFT_PER_MARLA, normalize_neighbourhood_token, normalize_text


ENGINEERED_NUMERIC_COLS = [
    "size_sqft",
    "log_size_sqft",
    "sqrt_size_sqft",
    "beds",
    "baths",
    "beds_missing",
    "baths_missing",
    "total_rooms",
    "baths_per_bed",
    "sqft_per_bed",
    "beds_per_marla",
]


class PropertyFeatureBuilder(BaseEstimator, TransformerMixin):
    """Create deterministic, inference-safe structural & location-hierarchy features.

    Accepts raw or partially normalized prediction inputs (DataFrame with city,
    purpose, location, neighbourhood, sub_location, beds, baths, size_sqft,
    property_type) and outputs a clean feature DataFrame with zero cross-row leakage.
    """

    def __init__(self, include_engineered_ratios: bool = True) -> None:
        self.include_engineered_ratios = include_engineered_ratios

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "PropertyFeatureBuilder":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Normalize categorical fields consistently with preprocessing
        df["city"] = df["city"].apply(normalize_text).fillna("Unknown")
        if "purpose" in df.columns:
            df["purpose"] = df["purpose"].apply(normalize_text).fillna("Unknown")
        else:
            df["purpose"] = "Unknown"

        df["location"] = df["location"].apply(normalize_text).fillna("Unknown")
        if "sub_location" in df.columns:
            df["sub_location"] = df["sub_location"].apply(normalize_text)
        else:
            df["sub_location"] = np.nan
        df["sub_location"] = df["sub_location"].fillna(df["location"].str.split(",").str[0].str.strip())

        if "neighbourhood" in df.columns:
            df["neighbourhood"] = df["neighbourhood"].apply(normalize_neighbourhood_token)
        else:
            df["neighbourhood"] = np.nan
        df["neighbourhood"] = df["neighbourhood"].fillna(df["sub_location"]).fillna("Unknown")

        if "property_type" in df.columns:
            df["property_type"] = df["property_type"].apply(normalize_text).fillna("Unknown")
        else:
            df["property_type"] = "House"

        # City-conditioned hierarchical location keys
        df["city_neighbourhood"] = df["city"] + "__" + df["neighbourhood"]
        df["city_sub_location"] = df["city"] + "__" + df["sub_location"]
        df["city_location"] = df["city"] + "__" + df["location"]

        # Numeric coercions
        df["size_sqft"] = pd.to_numeric(df["size_sqft"], errors="coerce").clip(lower=100.0)
        df["beds"] = pd.to_numeric(df["beds"], errors="coerce")
        df["baths"] = pd.to_numeric(df["baths"], errors="coerce")
        df.loc[df["beds"] <= 0, "beds"] = np.nan
        df.loc[df["baths"] <= 0, "baths"] = np.nan

        if self.include_engineered_ratios:
            df["log_size_sqft"] = np.log1p(df["size_sqft"])
            df["sqrt_size_sqft"] = np.sqrt(df["size_sqft"])
            df["beds_missing"] = df["beds"].isna().astype(float)
            df["baths_missing"] = df["baths"].isna().astype(float)

            # Safe row-level proxies for ratio calculations (original NaNs preserved for median imputer)
            beds_safe = df["beds"].fillna(np.clip(np.round(df["size_sqft"] / 650.0), 1.0, 8.0))
            baths_safe = df["baths"].fillna(beds_safe)
            marla = np.maximum(df["size_sqft"] / SQFT_PER_MARLA, 0.5)

            df["total_rooms"] = beds_safe + baths_safe
            df["baths_per_bed"] = baths_safe / np.maximum(beds_safe, 1.0)
            df["sqft_per_bed"] = df["size_sqft"] / np.maximum(beds_safe, 1.0)
            df["beds_per_marla"] = beds_safe / marla

        return df


class HierarchicalLocationEncoder(BaseEstimator, TransformerMixin):
    """Leakage-free smoothed target + frequency encoder across the location hierarchy.

    Computes out-of-fold smoothed target statistics during `fit_transform` on training
    data, and full-train smoothed mappings for `transform` on validation/test/inference.

    Hierarchy fallback order for each row:
        global prior -> city -> city_neighbourhood -> city_sub_location -> city_location
    Also emits price-per-sqft-aware (residualized on log_size_sqft or direct target)
    and count/frequency signals at each level.
    """

    def __init__(
        self,
        smoothing_city: float = 5.0,
        smoothing_nb: float = 10.0,
        smoothing_sub: float = 10.0,
        smoothing_loc: float = 10.0,
        n_folds: int = 5,
        random_state: int = 42,
        condition_on_purpose: bool = False,
    ) -> None:
        self.smoothing_city = smoothing_city
        self.smoothing_nb = smoothing_nb
        self.smoothing_sub = smoothing_sub
        self.smoothing_loc = smoothing_loc
        self.n_folds = n_folds
        self.random_state = random_state
        self.condition_on_purpose = condition_on_purpose

    @staticmethod
    def _build_hierarchy_maps(
        df: pd.DataFrame,
        y_arr: np.ndarray,
        smoothing_city: float,
        smoothing_nb: float,
        smoothing_sub: float,
        smoothing_loc: float,
        condition_on_purpose: bool,
    ) -> dict[str, object]:
        prefix = (df["purpose"].astype(str) + "__") if (condition_on_purpose and "purpose" in df.columns) else ""
        city_key = (prefix + df["city"].astype(str)).values
        nb_key = (prefix + df["city_neighbourhood"].astype(str)).values
        sub_key = (prefix + df["city_sub_location"].astype(str)).values
        loc_key = (prefix + df["city_location"].astype(str)).values

        work = pd.DataFrame(
            {
                "city": city_key,
                "city_neighbourhood": nb_key,
                "city_sub_location": sub_key,
                "city_location": loc_key,
                "target": y_arr.astype(float),
            }
        )
        global_mean = float(work["target"].mean())

        def smooth_level(col: str, parent_series: pd.Series, m: float) -> tuple[dict[str, float], dict[str, int]]:
            stats = work.groupby(col)["target"].agg(["count", "mean"])
            counts = stats["count"].to_dict()
            # Map each child key to its parent's smoothed value
            parent_lookup = work.drop_duplicates(subset=[col]).set_index(col)[parent_series.name].map(
                parent_series
            )
            parent_vals = parent_lookup.reindex(stats.index).fillna(global_mean)
            smoothed = (stats["count"] * stats["mean"] + m * parent_vals) / (stats["count"] + m)
            return smoothed.to_dict(), {str(k): int(v) for k, v in counts.items()}

        # Level 1: city -> smoothed against global_mean
        city_stats = work.groupby("city")["target"].agg(["count", "mean"])
        city_map = (
            (city_stats["count"] * city_stats["mean"] + smoothing_city * global_mean)
            / (city_stats["count"] + smoothing_city)
        ).to_dict()

        work["_city_prior"] = work["city"].map(city_map).fillna(global_mean)
        nb_stats = work.groupby("city_neighbourhood").agg(
            count=("target", "count"), mean=("target", "mean"), prior=("_city_prior", "first")
        )
        nb_map = (
            (nb_stats["count"] * nb_stats["mean"] + smoothing_nb * nb_stats["prior"])
            / (nb_stats["count"] + smoothing_nb)
        ).to_dict()
        nb_counts = {str(k): int(v) for k, v in nb_stats["count"].items()}

        work["_nb_prior"] = work["city_neighbourhood"].map(nb_map).fillna(work["_city_prior"])
        sub_stats = work.groupby("city_sub_location").agg(
            count=("target", "count"), mean=("target", "mean"), prior=("_nb_prior", "first")
        )
        sub_map = (
            (sub_stats["count"] * sub_stats["mean"] + smoothing_sub * sub_stats["prior"])
            / (sub_stats["count"] + smoothing_sub)
        ).to_dict()
        sub_counts = {str(k): int(v) for k, v in sub_stats["count"].items()}

        work["_sub_prior"] = work["city_sub_location"].map(sub_map).fillna(work["_nb_prior"])
        loc_stats = work.groupby("city_location").agg(
            count=("target", "count"), mean=("target", "mean"), prior=("_sub_prior", "first")
        )
        loc_map = (
            (loc_stats["count"] * loc_stats["mean"] + smoothing_loc * loc_stats["prior"])
            / (loc_stats["count"] + smoothing_loc)
        ).to_dict()
        loc_counts = {str(k): int(v) for k, v in loc_stats["count"].items()}

        return {
            "global_mean": global_mean,
            "city_map": city_map,
            "nb_map": nb_map,
            "sub_map": sub_map,
            "loc_map": loc_map,
            "nb_counts": nb_counts,
            "sub_counts": sub_counts,
            "loc_counts": loc_counts,
        }

    @staticmethod
    def _apply_hierarchy_maps(
        df: pd.DataFrame,
        maps: dict[str, object],
        condition_on_purpose: bool,
    ) -> np.ndarray:
        global_mean = float(maps["global_mean"])
        city_map: dict[str, float] = maps["city_map"]  # type: ignore[assignment]
        nb_map: dict[str, float] = maps["nb_map"]  # type: ignore[assignment]
        sub_map: dict[str, float] = maps["sub_map"]  # type: ignore[assignment]
        loc_map: dict[str, float] = maps["loc_map"]  # type: ignore[assignment]
        nb_counts: dict[str, int] = maps["nb_counts"]  # type: ignore[assignment]
        sub_counts: dict[str, int] = maps["sub_counts"]  # type: ignore[assignment]
        loc_counts: dict[str, int] = maps["loc_counts"]  # type: ignore[assignment]

        prefix = (df["purpose"].astype(str) + "__") if (condition_on_purpose and "purpose" in df.columns) else ""
        city_s = prefix + df["city"].astype(str)
        nb_s = prefix + df["city_neighbourhood"].astype(str)
        sub_s = prefix + df["city_sub_location"].astype(str)
        loc_s = prefix + df["city_location"].astype(str)

        city_val = city_s.map(city_map).fillna(global_mean)
        nb_val = nb_s.map(nb_map).fillna(city_val)
        sub_val = sub_s.map(sub_map).fillna(nb_val)
        loc_val = loc_s.map(loc_map).fillna(sub_val)

        nb_freq = np.log1p(nb_s.map(nb_counts).fillna(0).astype(float))
        sub_freq = np.log1p(sub_s.map(sub_counts).fillna(0).astype(float))
        loc_freq = np.log1p(loc_s.map(loc_counts).fillna(0).astype(float))

        # Relative premium of neighbourhood/location vs city average
        loc_vs_city = loc_val - city_val
        nb_vs_city = nb_val - city_val

        return np.column_stack(
            [
                nb_val.to_numpy(dtype=float),
                sub_val.to_numpy(dtype=float),
                loc_val.to_numpy(dtype=float),
                loc_vs_city.to_numpy(dtype=float),
                nb_vs_city.to_numpy(dtype=float),
                nb_freq.to_numpy(dtype=float),
                sub_freq.to_numpy(dtype=float),
                loc_freq.to_numpy(dtype=float),
            ]
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "HierarchicalLocationEncoder":
        y_arr = np.asarray(y, dtype=float)
        self.maps_ = self._build_hierarchy_maps(
            X,
            y_arr,
            self.smoothing_city,
            self.smoothing_nb,
            self.smoothing_sub,
            self.smoothing_loc,
            self.condition_on_purpose,
        )
        self.feature_names_out_ = [
            "te_city_neighbourhood",
            "te_city_sub_location",
            "te_city_location",
            "te_loc_vs_city",
            "te_nb_vs_city",
            "log_freq_city_neighbourhood",
            "log_freq_city_sub_location",
            "log_freq_city_location",
        ]
        return self

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray | pd.Series | None = None) -> np.ndarray:
        if y is None:
            raise ValueError("HierarchicalLocationEncoder requires target y during fit_transform.")
        y_arr = np.asarray(y, dtype=float)
        self.fit(X, y_arr)

        # Out-of-fold computation prevents in-sample target memorization
        out = np.zeros((len(X), 8), dtype=float)
        kf = KFold(n_splits=min(self.n_folds, max(2, len(X))), shuffle=True, random_state=self.random_state)
        for tr_idx, val_idx in kf.split(X):
            fold_maps = self._build_hierarchy_maps(
                X.iloc[tr_idx],
                y_arr[tr_idx],
                self.smoothing_city,
                self.smoothing_nb,
                self.smoothing_sub,
                self.smoothing_loc,
                self.condition_on_purpose,
            )
            out[val_idx] = self._apply_hierarchy_maps(X.iloc[val_idx], fold_maps, self.condition_on_purpose)
        return out

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self._apply_hierarchy_maps(X, self.maps_, self.condition_on_purpose)

    def get_feature_names_out(self, input_features: Iterable[str] | None = None) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)


def build_feature_pipeline(
    feature_mode: Literal["baseline", "engineered_ohe", "engineered_hybrid"] = "engineered_hybrid",
    include_purpose: bool = False,
    scale_numeric: bool = True,
    min_ohe_frequency: int = 5,
    smoothing: float = 10.0,
) -> Pipeline:
    """Build an unfitted end-to-end feature-engineering + encoding sklearn Pipeline.

    Modes:
    - `baseline`: raw core features (`size_sqft`, `beds`, `baths`) + OneHot(`city`, `city_neighbourhood`, `property_type`).
    - `engineered_ohe`: nonlinear area/room features + OneHot(`city`, `city_neighbourhood`, `city_sub_location`, `property_type`).
    - `engineered_hybrid`: nonlinear area/room features + Out-of-Fold Hierarchical Target/Frequency
      encoding (`city_location -> city_sub_location -> city_neighbourhood -> city`) + OneHot(`city`, `property_type`, top `city_neighbourhood`).
    """
    cat_cols = ["city", "property_type", "city_neighbourhood"]
    if include_purpose:
        cat_cols = ["purpose"] + cat_cols

    if feature_mode == "baseline":
        num_cols = ["size_sqft", "beds", "baths"]
        num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        ct = ColumnTransformer(
            transformers=[
                ("num", Pipeline(num_steps), num_cols),
                (
                    "cat",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=min_ohe_frequency,
                        sparse_output=False,
                    ),
                    cat_cols,
                ),
            ],
            remainder="drop",
        )
        return Pipeline(
            [
                ("builder", PropertyFeatureBuilder(include_engineered_ratios=False)),
                ("ct", ct),
            ]
        )

    num_cols = list(ENGINEERED_NUMERIC_COLS)
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    if feature_mode == "engineered_ohe":
        ohe_cols = cat_cols + ["city_sub_location"]
        ct = ColumnTransformer(
            transformers=[
                ("num", Pipeline(num_steps), num_cols),
                (
                    "cat",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=min_ohe_frequency,
                        sparse_output=False,
                    ),
                    ohe_cols,
                ),
            ],
            remainder="drop",
        )
        return Pipeline(
            [
                ("builder", PropertyFeatureBuilder(include_engineered_ratios=True)),
                ("ct", ct),
            ]
        )

    # engineered_hybrid: combines hierarchical OOF location target+frequency encoding with low-cardinality OHE
    loc_cols = ["city", "city_neighbourhood", "city_sub_location", "city_location"]
    if include_purpose:
        loc_cols = ["purpose"] + loc_cols
    loc_steps: list[tuple[str, object]] = [
        (
            "hier_te",
            HierarchicalLocationEncoder(
                smoothing_city=5.0,
                smoothing_nb=smoothing,
                smoothing_sub=smoothing,
                smoothing_loc=smoothing,
                condition_on_purpose=include_purpose,
            ),
        )
    ]
    if scale_numeric:
        loc_steps.append(("scaler", StandardScaler()))

    ct = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("loc_hier", Pipeline(loc_steps), loc_cols),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_ohe_frequency,
                    sparse_output=False,
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("builder", PropertyFeatureBuilder(include_engineered_ratios=True)),
            ("ct", ct),
        ]
    )
