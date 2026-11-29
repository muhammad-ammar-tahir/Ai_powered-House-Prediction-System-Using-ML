"""
Stage 5 Evaluation, City-Purpose Breakdown, Generalization & Error Analysis.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error

from src.preprocessing import SQFT_PER_MARLA


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute all required regression metrics in original PKR units."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": float(root_mean_squared_error(y_true_arr, y_pred_arr)),
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
        "median_ae": float(median_absolute_error(y_true_arr, y_pred_arr)),
    }


def evaluate_by_city_purpose(df_eval: pd.DataFrame, y_pred: np.ndarray) -> list[dict[str, Any]]:
    """Evaluate predictions separately across all 4 city-purpose market segments."""
    work = df_eval.copy()
    work["y_pred"] = np.maximum(np.asarray(y_pred, dtype=float), 0.0)

    results: list[dict[str, Any]] = []
    for city in ("Lahore", "Karachi"):
        for purpose in ("Buy", "Rent"):
            seg_df = work[(work["city"] == city) & (work["purpose"] == purpose)]
            metrics = compute_regression_metrics(seg_df["price_pkr"].values, seg_df["y_pred"].values)
            results.append(
                {
                    "segment": f"{city} {purpose}",
                    "city": city,
                    "purpose": purpose,
                    "n_records": int(len(seg_df)),
                    **metrics,
                }
            )
    return results


def run_error_analysis(df_test: pd.DataFrame, y_pred: np.ndarray) -> dict[str, Any]:
    """Produce comprehensive error analysis across segments, size tiers, price tiers, and worst misses."""
    work = df_test.copy()
    work["y_true"] = work["price_pkr"].astype(float)
    work["y_pred"] = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    work["error"] = work["y_pred"] - work["y_true"]  # >0 = overprediction, <0 = underprediction
    work["abs_error"] = work["error"].abs()
    work["pct_error"] = work["abs_error"] / np.maximum(work["y_true"], 1.0)
    work["size_marla_calc"] = work["size_sqft"] / SQFT_PER_MARLA

    # Size bucket breakdown
    bins = [0.0, 5.5, 10.5, 20.5, 1000.0]
    labels = ["<=5.5 Marla", "5.5-10.5 Marla", "10.5-20.5 Marla", ">20.5 Marla"]
    work["size_bucket"] = pd.cut(work["size_marla_calc"], bins=bins, labels=labels)

    by_size_purpose: list[dict[str, Any]] = []
    for purpose in ("Buy", "Rent"):
        for bucket in labels:
            sub = work[(work["purpose"] == purpose) & (work["size_bucket"] == bucket)]
            if len(sub) == 0:
                continue
            m = compute_regression_metrics(sub["y_true"].values, sub["y_pred"].values)
            by_size_purpose.append(
                {
                    "purpose": purpose,
                    "size_bucket": bucket,
                    "n": int(len(sub)),
                    "bias_mean_err": float(sub["error"].mean()),
                    "median_pct_error": float(sub["pct_error"].median()),
                    **m,
                }
            )

    # Price quartile breakdown per purpose
    by_price_tier: list[dict[str, Any]] = []
    for purpose in ("Buy", "Rent"):
        sub_p = work[work["purpose"] == purpose].copy()
        sub_p["price_tier"] = pd.qcut(sub_p["y_true"], q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])
        for tier, grp in sub_p.groupby("price_tier", observed=True):
            m = compute_regression_metrics(grp["y_true"].values, grp["y_pred"].values)
            by_price_tier.append(
                {
                    "purpose": purpose,
                    "price_tier": str(tier),
                    "n": int(len(grp)),
                    "bias_mean_err": float(grp["error"].mean()),
                    "median_pct_error": float(grp["pct_error"].median()),
                    **m,
                }
            )

    # Bias summary by segment (under vs overprediction)
    bias_by_segment: list[dict[str, Any]] = []
    for seg, grp in work.groupby("segment"):
        bias_by_segment.append(
            {
                "segment": seg,
                "n": int(len(grp)),
                "overpredict_pct": float((grp["error"] > 0).mean() * 100.0),
                "mean_signed_error": float(grp["error"].mean()),
                "median_signed_error": float(grp["error"].median()),
                "median_abs_pct_error": float(grp["pct_error"].median() * 100.0),
            }
        )

    # Top 5 worst misses per purpose
    worst_cases: dict[str, list[dict[str, Any]]] = {}
    cols = [
        "listing_id",
        "city",
        "purpose",
        "location",
        "size_marla_calc",
        "beds",
        "baths",
        "y_true",
        "y_pred",
        "error",
        "pct_error",
        "title",
    ]
    for purpose in ("Buy", "Rent"):
        sub = work[work["purpose"] == purpose].nlargest(5, "abs_error")
        worst_cases[purpose] = [
            {
                "listing_id": int(r["listing_id"]),
                "city": r["city"],
                "location": r["location"],
                "size_marla": round(float(r["size_marla_calc"]), 2),
                "beds": None if pd.isna(r["beds"]) else int(r["beds"]),
                "baths": None if pd.isna(r["baths"]) else int(r["baths"]),
                "actual_pkr": float(r["y_true"]),
                "predicted_pkr": float(r["y_pred"]),
                "signed_error_pkr": float(r["error"]),
                "abs_pct_error": round(float(r["pct_error"] * 100.0), 1),
                "title": str(r["title"])[:90],
            }
            for _, r in sub[cols].iterrows()
        ]

    # Top error locations (min 5 test samples)
    by_city_top_nb_err: dict[str, list[dict[str, Any]]] = {}
    for purpose in ("Buy", "Rent"):
        sub = work[work["purpose"] == purpose]
        nb_agg = (
            sub.groupby(["city", "neighbourhood"])
            .agg(
                n=("abs_error", "count"),
                mae=("abs_error", "mean"),
                med_pct_err=("pct_error", "median"),
            )
            .reset_index()
        )
        nb_agg = nb_agg[nb_agg["n"] >= 5].sort_values("med_pct_err", ascending=False).head(6)
        by_city_top_nb_err[purpose] = nb_agg.to_dict("records")

    return {
        "bias_by_segment": bias_by_segment,
        "by_size_purpose": by_size_purpose,
        "by_price_tier": by_price_tier,
        "worst_cases": worst_cases,
        "highest_error_neighbourhoods": by_city_top_nb_err,
    }


def compute_input_permutation_importance(
    fitted_model: Any,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    feature_cols: list[str],
    random_state: int = 42,
) -> list[dict[str, float | str]]:
    """Compute permutation importance on raw input columns using negative MAE in PKR."""
    res = permutation_importance(
        fitted_model,
        X_eval[feature_cols],
        y_eval,
        scoring="neg_mean_absolute_error",
        n_repeats=8,
        random_state=random_state,
        n_jobs=1,
    )
    items = [
        {
            "feature": col,
            "mae_increase_mean": float(res.importances_mean[i]),
            "mae_increase_std": float(res.importances_std[i]),
        }
        for i, col in enumerate(feature_cols)
    ]
    items.sort(key=lambda d: d["mae_increase_mean"], reverse=True)
    return items
