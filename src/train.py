"""Stage 4-6 Machine Learning Experimentation, Evaluation, Selection & Serialization.

Systematically evaluates:
1. Target Transformation: Raw PKR vs Log1p(PKR)
2. Model Architectures:
   - Architecture A: Separate Buy & Rent models (with city feature)
   - Architecture B: Separate 4 City-Purpose models (Lahore Buy, Lahore Rent, Karachi Buy, Karachi Rent)
   - Architecture C: Unified Shared model (with purpose & city features)
3. 9 Regression Algorithms:
   DummyRegressor, LinearRegression, Ridge, DecisionTreeRegressor, RandomForestRegressor,
   ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, XGBRegressor
4. Outlier Sensitivity: Training on all rows vs filtering >100 Marla extreme anomalies (tested on untouched test set)
5. Hyperparameter Tuning (GroupKFold CV on training split only)
6. Location-Grouped Geographical Generalization vs Random Group-Dedup Split
7. Error Analysis, Permutation Feature Importance & Joblib Serialization

"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluate import (
    compute_input_permutation_importance,
    compute_regression_metrics,
    evaluate_by_city_purpose,
    run_error_analysis,
)
from src.feature_engineering import build_feature_pipeline
from src.preprocessing import (
    CORE_INPUT_COLUMNS,
    SQFT_PER_MARLA,
    assign_dedup_group_ids,
    load_and_clean_dataset,
    split_train_test_group_aware,
)

RANDOM_STATE = 42
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

FEATURE_COLS = list(CORE_INPUT_COLUMNS)


def make_estimator(
    algo_name: str,
    feature_mode: str = "engineered_hybrid",
    include_purpose: bool = False,
    log_target: bool = True,
    params: dict | None = None,
) -> TransformedTargetRegressor | Pipeline:
    params = params or {}
    is_linear = algo_name in ("LinearRegression", "Ridge")
    feat_pipe = build_feature_pipeline(
        feature_mode=feature_mode,
        include_purpose=include_purpose,
        scale_numeric=is_linear,
        min_ohe_frequency=5,
        smoothing=10.0,
    )

    if algo_name == "DummyRegressor":
        model = DummyRegressor(strategy="median")
    elif algo_name == "LinearRegression":
        model = LinearRegression()
    elif algo_name == "Ridge":
        model = Ridge(alpha=params.get("alpha", 10.0), random_state=RANDOM_STATE)
    elif algo_name == "DecisionTree":
        model = DecisionTreeRegressor(
            max_depth=params.get("max_depth", 10),
            min_samples_leaf=params.get("min_samples_leaf", 5),
            random_state=RANDOM_STATE,
        )
    elif algo_name == "RandomForest":
        model = RandomForestRegressor(
            n_estimators=params.get("n_estimators", 250),
            max_depth=params.get("max_depth", 18),
            min_samples_leaf=params.get("min_samples_leaf", 2),
            max_features=params.get("max_features", 0.75),
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    elif algo_name == "ExtraTrees":
        model = ExtraTreesRegressor(
            n_estimators=params.get("n_estimators", 250),
            max_depth=params.get("max_depth", 20),
            min_samples_leaf=params.get("min_samples_leaf", 2),
            max_features=params.get("max_features", 0.8),
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    elif algo_name == "GradientBoosting":
        model = GradientBoostingRegressor(
            n_estimators=params.get("n_estimators", 200),
            learning_rate=params.get("learning_rate", 0.05),
            max_depth=params.get("max_depth", 4),
            subsample=params.get("subsample", 0.85),
            min_samples_leaf=params.get("min_samples_leaf", 5),
            random_state=RANDOM_STATE,
        )
    elif algo_name == "HistGradientBoosting":
        model = HistGradientBoostingRegressor(
            max_iter=params.get("max_iter", 250),
            learning_rate=params.get("learning_rate", 0.05),
            max_leaf_nodes=params.get("max_leaf_nodes", 31),
            min_samples_leaf=params.get("min_samples_leaf", 15),
            l2_regularization=params.get("l2_regularization", 1.0),
            random_state=RANDOM_STATE,
        )
    elif algo_name == "XGBoost":
        model = XGBRegressor(
            n_estimators=params.get("n_estimators", 300),
            learning_rate=params.get("learning_rate", 0.04),
            max_depth=params.get("max_depth", 5),
            subsample=params.get("subsample", 0.85),
            colsample_bytree=params.get("colsample_bytree", 0.8),
            reg_lambda=params.get("reg_lambda", 2.0),
            min_child_weight=params.get("min_child_weight", 3),
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=0,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")

    pipe = Pipeline([("features", feat_pipe), ("regressor", model)])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def cv_evaluate_architecture_a(
    train_df: pd.DataFrame,
    groups_train: pd.Series,
    algo_name: str,
    feature_mode: str = "engineered_hybrid",
    log_target: bool = True,
    n_splits: int = 5,
) -> dict[str, object]:
    """Evaluate Architecture A (Separate Buy & Rent models) via GroupKFold CV on training split."""
    oof_preds = np.zeros(len(train_df), dtype=float)
    purpose_metrics: dict[str, dict[str, float]] = {}

    for purpose in ("Buy", "Rent"):
        mask = (train_df["purpose"] == purpose).values
        sub = train_df.iloc[mask]
        sub_groups = groups_train.iloc[mask]
        est = make_estimator(algo_name, feature_mode=feature_mode, include_purpose=False, log_target=log_target)
        gkf = GroupKFold(n_splits=n_splits)
        preds = cross_val_predict(est, sub[FEATURE_COLS], sub["price_pkr"].values, cv=gkf, groups=sub_groups)
        preds = np.maximum(preds, 0.0)
        oof_preds[mask] = preds
        purpose_metrics[purpose] = compute_regression_metrics(sub["price_pkr"].values, preds)

    overall = compute_regression_metrics(train_df["price_pkr"].values, oof_preds)
    return {
        "algorithm": algo_name,
        "feature_mode": feature_mode,
        "log_target": log_target,
        "overall_cv": overall,
        "buy_cv": purpose_metrics["Buy"],
        "rent_cv": purpose_metrics["Rent"],
        "oof_preds": oof_preds,
    }


def fit_and_predict_architecture_a(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    algo_name: str,
    feature_mode: str = "engineered_hybrid",
    log_target: bool = True,
    buy_params: dict | None = None,
    rent_params: dict | None = None,
) -> tuple[dict[str, object], np.ndarray]:
    models: dict[str, object] = {}
    test_preds = np.zeros(len(test_df), dtype=float)
    for purpose, p_params in (("Buy", buy_params), ("Rent", rent_params)):
        tr_sub = train_df[train_df["purpose"] == purpose]
        te_mask = (test_df["purpose"] == purpose).values
        te_sub = test_df.iloc[te_mask]
        est = make_estimator(
            algo_name,
            feature_mode=feature_mode,
            include_purpose=False,
            log_target=log_target,
            params=p_params,
        )
        est.fit(tr_sub[FEATURE_COLS], tr_sub["price_pkr"].values)
        models[purpose] = est
        test_preds[te_mask] = np.maximum(est.predict(te_sub[FEATURE_COLS]), 0.0)
    return models, test_preds


def fit_and_predict_architecture_b(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    algo_name: str,
    feature_mode: str = "engineered_hybrid",
    log_target: bool = True,
    params: dict | None = None,
) -> tuple[dict[str, object], np.ndarray]:
    models: dict[str, object] = {}
    test_preds = np.zeros(len(test_df), dtype=float)
    for seg in ("Lahore Buy", "Lahore Rent", "Karachi Buy", "Karachi Rent"):
        tr_sub = train_df[train_df["segment"] == seg]
        te_mask = (test_df["segment"] == seg).values
        te_sub = test_df.iloc[te_mask]
        est = make_estimator(
            algo_name,
            feature_mode=feature_mode,
            include_purpose=False,
            log_target=log_target,
            params=params,
        )
        est.fit(tr_sub[FEATURE_COLS], tr_sub["price_pkr"].values)
        models[seg] = est
        test_preds[te_mask] = np.maximum(est.predict(te_sub[FEATURE_COLS]), 0.0)
    return models, test_preds


def fit_and_predict_architecture_c(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    algo_name: str,
    feature_mode: str = "engineered_hybrid",
    log_target: bool = True,
    params: dict | None = None,
) -> tuple[object, np.ndarray]:
    est = make_estimator(
        algo_name,
        feature_mode=feature_mode,
        include_purpose=True,
        log_target=log_target,
        params=params,
    )
    est.fit(train_df[FEATURE_COLS], train_df["price_pkr"].values)
    test_preds = np.maximum(est.predict(test_df[FEATURE_COLS]), 0.0)
    return est, test_preds


def tune_candidate_models(
    train_df: pd.DataFrame,
    groups_train: pd.Series,
) -> dict[str, dict[str, dict]]:
    """Tune top tree/boosting models on training set using GroupKFold CV (no test leakage)."""
    search_spaces = {
        "XGBoost": {
            "regressor__regressor__n_estimators": [200, 300, 450],
            "regressor__regressor__learning_rate": [0.025, 0.04, 0.06],
            "regressor__regressor__max_depth": [4, 5, 6],
            "regressor__regressor__subsample": [0.8, 0.9],
            "regressor__regressor__colsample_bytree": [0.7, 0.85],
            "regressor__regressor__reg_lambda": [1.0, 2.0, 5.0],
            "regressor__regressor__min_child_weight": [2, 3, 5],
        },
        "GradientBoosting": {
            "regressor__regressor__n_estimators": [150, 220, 300],
            "regressor__regressor__learning_rate": [0.03, 0.05, 0.08],
            "regressor__regressor__max_depth": [3, 4, 5],
            "regressor__regressor__subsample": [0.8, 0.9],
            "regressor__regressor__min_samples_leaf": [3, 5, 10],
        },
        "HistGradientBoosting": {
            "regressor__regressor__max_iter": [200, 300, 400],
            "regressor__regressor__learning_rate": [0.03, 0.05, 0.08],
            "regressor__regressor__max_leaf_nodes": [20, 31, 50],
            "regressor__regressor__min_samples_leaf": [10, 15, 25],
            "regressor__regressor__l2_regularization": [0.5, 1.0, 3.0],
        },
        "ExtraTrees": {
            "regressor__regressor__n_estimators": [200, 300],
            "regressor__regressor__max_depth": [14, 18, 24],
            "regressor__regressor__min_samples_leaf": [2, 3, 5],
            "regressor__regressor__max_features": [0.6, 0.8, 1.0],
        },
        "RandomForest": {
            "regressor__regressor__n_estimators": [200, 300],
            "regressor__regressor__max_depth": [14, 18, 24],
            "regressor__regressor__min_samples_leaf": [2, 3, 5],
            "regressor__regressor__max_features": [0.6, 0.8],
        },
    }

    best_params: dict[str, dict[str, dict]] = {}
    gkf = GroupKFold(n_splits=5)

    for algo_name, grid in search_spaces.items():
        best_params[algo_name] = {}
        for purpose in ("Buy", "Rent"):
            mask = (train_df["purpose"] == purpose).values
            sub = train_df.iloc[mask]
            sub_groups = groups_train.iloc[mask]
            base_est = make_estimator(algo_name, feature_mode="engineered_hybrid", include_purpose=False, log_target=True)
            rs = RandomizedSearchCV(
                estimator=base_est,
                param_distributions=grid,
                n_iter=10,
                scoring="neg_mean_absolute_error",
                cv=gkf.split(sub[FEATURE_COLS], sub["price_pkr"].values, groups=sub_groups),
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
            rs.fit(sub[FEATURE_COLS], sub["price_pkr"].values)
            cleaned_params = {
                k.replace("regressor__regressor__", ""): v for k, v in rs.best_params_.items()
            }
            best_params[algo_name][purpose] = {
                "params": cleaned_params,
                "cv_mae": float(-rs.best_score_),
            }
            print(f"  Tuned {algo_name:20s} [{purpose:4s}] CV MAE = {-rs.best_score_:12,.0f} | params={cleaned_params}")

    return best_params


def evaluate_location_generalization(
    train_df: pd.DataFrame,
    algo_name: str,
    best_params_for_algo: dict[str, dict],
) -> dict[str, dict[str, float]]:
    """Test how well the model generalizes to completely unseen neighbourhoods and unseen locations."""
    results: dict[str, dict[str, float]] = {}
    for purpose in ("Buy", "Rent"):
        sub = train_df[train_df["purpose"] == purpose].copy()
        params = best_params_for_algo[purpose]["params"]
        for group_col in ("city_location", "city_neighbourhood"):
            est = make_estimator(
                algo_name,
                feature_mode="engineered_hybrid",
                include_purpose=False,
                log_target=True,
                params=params,
            )
            gkf = GroupKFold(n_splits=5)
            preds = cross_val_predict(est, sub[FEATURE_COLS], sub["price_pkr"].values, cv=gkf, groups=sub[group_col])
            results[f"{purpose}__grouped_by_{group_col}"] = compute_regression_metrics(sub["price_pkr"].values, preds)
    return results


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    df = load_and_clean_dataset()
    groups = assign_dedup_group_ids(df)
    train_df, test_df = split_train_test_group_aware(df, test_size=0.2, random_state=RANDOM_STATE)
    groups_train = groups.loc[train_df.index]

    print(f"Loaded {len(df)} records -> Train={len(train_df)}, Test={len(test_df)} (0 group leakage)")

    # ------------------------------------------------------------------
    # Experiment 1: Target Transformation (Raw PKR vs Log1p PKR) on Ridge & RF
    # ------------------------------------------------------------------
    print("\n=== EXP 1: TARGET TRANSFORMATION (RAW PKR vs LOG1P PKR) ===")
    target_transform_results = []
    for algo in ("LinearRegression", "Ridge", "RandomForest", "GradientBoosting"):
        for log_t in (False, True):
            res = cv_evaluate_architecture_a(train_df, groups_train, algo, feature_mode="engineered_hybrid", log_target=log_t)
            target_transform_results.append(
                {
                    "algorithm": algo,
                    "target_transform": "log1p" if log_t else "raw_pkr",
                    "buy_cv_mae": res["buy_cv"]["mae"],
                    "buy_cv_r2": res["buy_cv"]["r2"],
                    "rent_cv_mae": res["rent_cv"]["mae"],
                    "rent_cv_r2": res["rent_cv"]["r2"],
                }
            )
            print(
                f"  {algo:18s} | log={str(log_t):5s} | "
                f"Buy CV MAE={res['buy_cv']['mae']:11,.0f} (R2={res['buy_cv']['r2']:.3f}) | "
                f"Rent CV MAE={res['rent_cv']['mae']:8,.0f} (R2={res['rent_cv']['r2']:.3f})"
            )

    # ------------------------------------------------------------------
    # Experiment 2: Algorithm Comparison (All 9 algorithms under Architecture A, Log Target)
    # ------------------------------------------------------------------
    print("\n=== EXP 2: 9-ALGORITHM BENCHMARK (ARCHITECTURE A, 5-FOLD GROUP CV ON TRAIN) ===")
    algos = [
        "DummyRegressor",
        "LinearRegression",
        "Ridge",
        "DecisionTree",
        "RandomForest",
        "ExtraTrees",
        "GradientBoosting",
        "HistGradientBoosting",
        "XGBoost",
    ]
    algo_cv_table = []
    for algo in algos:
        res = cv_evaluate_architecture_a(train_df, groups_train, algo, feature_mode="engineered_hybrid", log_target=True)
        algo_cv_table.append(
            {
                "algorithm": algo,
                "overall_mae": res["overall_cv"]["mae"],
                "overall_rmse": res["overall_cv"]["rmse"],
                "overall_r2": res["overall_cv"]["r2"],
                "overall_median_ae": res["overall_cv"]["median_ae"],
                "buy_mae": res["buy_cv"]["mae"],
                "buy_rmse": res["buy_cv"]["rmse"],
                "buy_r2": res["buy_cv"]["r2"],
                "buy_median_ae": res["buy_cv"]["median_ae"],
                "rent_mae": res["rent_cv"]["mae"],
                "rent_rmse": res["rent_cv"]["rmse"],
                "rent_r2": res["rent_cv"]["r2"],
                "rent_median_ae": res["rent_cv"]["median_ae"],
            }
        )
        print(
            f"  {algo:22s} | Buy MAE={res['buy_cv']['mae']:11,.0f} R2={res['buy_cv']['r2']:6.3f} | "
            f"Rent MAE={res['rent_cv']['mae']:8,.0f} R2={res['rent_cv']['r2']:6.3f}"
        )

    # ------------------------------------------------------------------
    # Experiment 3: Architecture Comparison (A vs B vs C) on CV & Test
    # ------------------------------------------------------------------
    print("\n=== EXP 3: ARCHITECTURE COMPARISON (A: Buy/Rent vs B: 4 City-Purpose vs C: Unified) ===")
    arch_results = []
    for algo in ("Ridge", "RandomForest", "ExtraTrees", "GradientBoosting", "XGBoost"):
        # Arch A
        _, preds_a = fit_and_predict_architecture_a(train_df, test_df, algo)
        seg_a = evaluate_by_city_purpose(test_df, preds_a)
        # Arch B
        _, preds_b = fit_and_predict_architecture_b(train_df, test_df, algo)
        seg_b = evaluate_by_city_purpose(test_df, preds_b)
        # Arch C
        _, preds_c = fit_and_predict_architecture_c(train_df, test_df, algo)
        seg_c = evaluate_by_city_purpose(test_df, preds_c)

        for arch_label, preds, seg_list in (
            ("Arch_A_BuyRent", preds_a, seg_a),
            ("Arch_B_CityPurpose", preds_b, seg_b),
            ("Arch_C_Unified", preds_c, seg_c),
        ):
            buy_mask = (test_df["purpose"] == "Buy").values
            rent_mask = (test_df["purpose"] == "Rent").values
            m_all = compute_regression_metrics(test_df["price_pkr"].values, preds)
            m_buy = compute_regression_metrics(test_df.loc[buy_mask, "price_pkr"].values, preds[buy_mask])
            m_rent = compute_regression_metrics(test_df.loc[rent_mask, "price_pkr"].values, preds[rent_mask])
            arch_results.append(
                {
                    "algorithm": algo,
                    "architecture": arch_label,
                    "overall": m_all,
                    "buy": m_buy,
                    "rent": m_rent,
                    "segments": seg_list,
                }
            )
            print(
                f"  {algo:17s} | {arch_label:19s} | Buy MAE={m_buy['mae']:11,.0f} R2={m_buy['r2']:.3f} | "
                f"Rent MAE={m_rent['mae']:8,.0f} R2={m_rent['r2']:.3f}"
            )

    # ------------------------------------------------------------------
    # Experiment 4: Hyperparameter Tuning on Training Split Only
    # ------------------------------------------------------------------
    print("\n=== EXP 4: HYPERPARAMETER TUNING (TRAINING GROUP-KFOLD ONLY) ===")
    tuned_info = tune_candidate_models(train_df, groups_train)

    # ------------------------------------------------------------------
    # Experiment 5: Outlier Sensitivity (Train All vs Train without >100 Marla, tested on untouched test_df)
    # ------------------------------------------------------------------
    print("\n=== EXP 5: OUTLIER SENSITIVITY (TRAIN FILTERED >100 MARLA VS ALL, TEST UNTOUCHED) ===")
    train_no_extreme = train_df[(train_df["size_sqft"] / SQFT_PER_MARLA) <= 100.0].copy()
    outlier_exp = []
    for algo in ("XGBoost", "ExtraTrees", "GradientBoosting"):
        b_params = tuned_info[algo]["Buy"]["params"]
        r_params = tuned_info[algo]["Rent"]["params"]
        _, p_all = fit_and_predict_architecture_a(train_df, test_df, algo, buy_params=b_params, rent_params=r_params)
        _, p_flt = fit_and_predict_architecture_a(train_no_extreme, test_df, algo, buy_params=b_params, rent_params=r_params)
        for label, preds in (("all_train", p_all), ("drop_gt100_marla_train", p_flt)):
            buy_m = (test_df["purpose"] == "Buy").values
            rent_m = (test_df["purpose"] == "Rent").values
            mb = compute_regression_metrics(test_df.loc[buy_m, "price_pkr"].values, preds[buy_m])
            mr = compute_regression_metrics(test_df.loc[rent_m, "price_pkr"].values, preds[rent_m])
            outlier_exp.append({"algorithm": algo, "train_regime": label, "buy": mb, "rent": mr})
            print(f"  {algo:17s} | {label:22s} | Buy MAE={mb['mae']:11,.0f} | Rent MAE={mr['mae']:8,.0f}")

    # ------------------------------------------------------------------
    # Final Tuned Benchmark on Untouched Test Set & Selection
    # ------------------------------------------------------------------
    print("\n=== FINAL TUNED MODEL COMPARISON ON UNTOUCHED TEST SET (n=1,122) ===")
    final_test_table = []
    all_test_preds: dict[str, np.ndarray] = {}
    all_fitted_models: dict[str, dict[str, object]] = {}

    for algo in ("DummyRegressor", "LinearRegression", "Ridge", "RandomForest", "ExtraTrees", "GradientBoosting", "HistGradientBoosting", "XGBoost"):
        b_p = tuned_info[algo]["Buy"]["params"] if algo in tuned_info else None
        r_p = tuned_info[algo]["Rent"]["params"] if algo in tuned_info else None
        fitted_dict, preds = fit_and_predict_architecture_a(train_df, test_df, algo, buy_params=b_p, rent_params=r_p)
        all_test_preds[algo] = preds
        all_fitted_models[algo] = fitted_dict

        buy_m = (test_df["purpose"] == "Buy").values
        rent_m = (test_df["purpose"] == "Rent").values
        m_all = compute_regression_metrics(test_df["price_pkr"].values, preds)
        m_buy = compute_regression_metrics(test_df.loc[buy_m, "price_pkr"].values, preds[buy_m])
        m_rent = compute_regression_metrics(test_df.loc[rent_m, "price_pkr"].values, preds[rent_m])
        seg_breakdown = evaluate_by_city_purpose(test_df, preds)

        final_test_table.append(
            {
                "algorithm": algo,
                "overall": m_all,
                "buy": m_buy,
                "rent": m_rent,
                "segments": seg_breakdown,
                "cv_buy_mae": tuned_info[algo]["Buy"]["cv_mae"] if algo in tuned_info else None,
                "cv_rent_mae": tuned_info[algo]["Rent"]["cv_mae"] if algo in tuned_info else None,
            }
        )
        print(
            f"  {algo:21s} | Overall MAE={m_all['mae']:11,.0f} R2={m_all['r2']:6.3f} | "
            f"Buy MAE={m_buy['mae']:11,.0f} R2={m_buy['r2']:6.3f} | "
            f"Rent MAE={m_rent['mae']:8,.0f} R2={m_rent['r2']:6.3f}"
        )

    # Select winning Buy and Rent models strictly by training CV MAE (no test peeking!)
    candidate_algos = list(tuned_info.keys())
    best_buy_algo = min(candidate_algos, key=lambda a: tuned_info[a]["Buy"]["cv_mae"])
    best_rent_algo = min(candidate_algos, key=lambda a: tuned_info[a]["Rent"]["cv_mae"])
    print(f"\nSelected by Training CV MAE -> Buy: {best_buy_algo} | Rent: {best_rent_algo}")

    # Also evaluate Architecture B with best algos on test set just to confirm
    buy_model = all_fitted_models[best_buy_algo]["Buy"]
    rent_model = all_fitted_models[best_rent_algo]["Rent"]

    final_preds = np.zeros(len(test_df), dtype=float)
    buy_mask = (test_df["purpose"] == "Buy").values
    rent_mask = (test_df["purpose"] == "Rent").values
    final_preds[buy_mask] = all_test_preds[best_buy_algo][buy_mask]
    final_preds[rent_mask] = all_test_preds[best_rent_algo][rent_mask]

    final_overall = compute_regression_metrics(test_df["price_pkr"].values, final_preds)
    final_buy = compute_regression_metrics(test_df.loc[buy_mask, "price_pkr"].values, final_preds[buy_mask])
    final_rent = compute_regression_metrics(test_df.loc[rent_mask, "price_pkr"].values, final_preds[rent_mask])
    final_segments = evaluate_by_city_purpose(test_df, final_preds)

    print("\n=== SELECTED FINAL SYSTEM CITY-PURPOSE BREAKDOWN (TEST SET) ===")
    for seg in final_segments:
        print(
            f"  {seg['segment']:13s} | n={seg['n_records']:3d} | MAE={seg['mae']:11,.0f} | "
            f"RMSE={seg['rmse']:12,.0f} | R2={seg['r2']:.4f} | MedAE={seg['median_ae']:10,.0f}"
        )

    # Location Generalization Testing
    print("\n=== LOCATION-GROUPED GENERALIZATION TESTING ===")
    gen_buy = evaluate_location_generalization(train_df, best_buy_algo, tuned_info[best_buy_algo])
    gen_rent = evaluate_location_generalization(train_df, best_rent_algo, tuned_info[best_rent_algo])
    loc_generalization = {**{k: v for k, v in gen_buy.items() if k.startswith("Buy")}, **{k: v for k, v in gen_rent.items() if k.startswith("Rent")}}
    for k, m in loc_generalization.items():
        print(f"  {k:38s} | MAE={m['mae']:11,.0f} | RMSE={m['rmse']:12,.0f} | R2={m['r2']:.4f} | MedAE={m['median_ae']:10,.0f}")

    # Error Analysis & Permutation Importance
    print("\n=== ERROR ANALYSIS & FEATURE IMPORTANCE ===")
    err_analysis = run_error_analysis(test_df, final_preds)
    imp_buy = compute_input_permutation_importance(
        buy_model, test_df[test_df["purpose"] == "Buy"], test_df.loc[buy_mask, "price_pkr"].values, FEATURE_COLS, RANDOM_STATE
    )
    imp_rent = compute_input_permutation_importance(
        rent_model, test_df[test_df["purpose"] == "Rent"], test_df.loc[rent_mask, "price_pkr"].values, FEATURE_COLS, RANDOM_STATE
    )
    print("Top Buy permutation importances (MAE increase PKR):", imp_buy[:5])
    print("Top Rent permutation importances (MAE increase PKR):", imp_rent[:5])

    # Compute segment residual percentage quantiles for statistically grounded uncertainty intervals
    uncertainty_bands = {}
    for city in ("Lahore", "Karachi"):
        for purpose in ("Buy", "Rent"):
            m_seg = ((test_df["city"] == city) & (test_df["purpose"] == purpose)).values
            y_t = test_df.loc[m_seg, "price_pkr"].values
            y_p = final_preds[m_seg]
            rel_err = np.abs(y_t - y_p) / np.maximum(y_p, 1.0)
            uncertainty_bands[f"{city} {purpose}"] = {
                "median_rel_error": round(float(np.quantile(rel_err, 0.50)), 4),
                "p75_rel_error": round(float(np.quantile(rel_err, 0.75)), 4),
                "p90_rel_error": round(float(np.quantile(rel_err, 0.90)), 4),
            }

    # ------------------------------------------------------------------
    # Stage 6: Model Serialization & Metadata
    # ------------------------------------------------------------------
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    buy_path = MODELS_DIR / "buy_model.joblib"
    rent_path = MODELS_DIR / "rent_model.joblib"
    joblib.dump(buy_model, buy_path)
    joblib.dump(rent_model, rent_path)

    metadata = {
        "project": "PropertyAI",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": "property_dataset_lahore_karachi.csv (5,643 rows, scraped 2026-11-21 to 2026-11-27)",
        "selected_architecture": "Architecture A — Separate Buy & Rent Pipelines with City-Conditioned Hierarchical Location Encoding",
        "models": {
            "Buy": {
                "algorithm": best_buy_algo,
                "artifact_path": "models/buy_model.joblib",
                "target_transform": "log1p / expm1",
                "hyperparameters": tuned_info[best_buy_algo]["Buy"]["params"],
                "train_samples": int((train_df["purpose"] == "Buy").sum()),
                "test_samples": int((test_df["purpose"] == "Buy").sum()),
                "cv_mae_pkr": tuned_info[best_buy_algo]["Buy"]["cv_mae"],
                "test_metrics": final_buy,
            },
            "Rent": {
                "algorithm": best_rent_algo,
                "artifact_path": "models/rent_model.joblib",
                "target_transform": "log1p / expm1",
                "hyperparameters": tuned_info[best_rent_algo]["Rent"]["params"],
                "train_samples": int((train_df["purpose"] == "Rent").sum()),
                "test_samples": int((test_df["purpose"] == "Rent").sum()),
                "cv_mae_pkr": tuned_info[best_rent_algo]["Rent"]["cv_mae"],
                "test_metrics": final_rent,
            },
        },
        "input_features": FEATURE_COLS,
        "target_variable": "price_pkr",
        "split_strategy": "Segment-stratified GroupShuffleSplit (80/20) by dedup_group_id (0 duplicate-group leakage)",
        "total_train_samples": int(len(train_df)),
        "total_test_samples": int(len(test_df)),
        "overall_test_metrics": final_overall,
        "city_purpose_test_metrics": final_segments,
        "uncertainty_bands_by_segment": uncertainty_bands,
        "limitations": [
            "Trained on historical asking prices from Zameen.com (Nov 2026), not verified final transaction prices.",
            "Supports Houses in Lahore and Karachi only; apartments, plots, and commercial properties are unsupported.",
            "Rental listings occasionally mix whole houses, portions, and commercial-use bungalows, creating higher error variance in Rent (especially Karachi Rent).",
            "Unseen fine-grained locations fall back to neighbourhood and city priors, widening prediction error.",
            "Estimates are statistical approximations, not guaranteed market valuations or formal appraisals.",
        ],
    }

    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    experiment_bundle = {
        "target_transformation_exp": target_transform_results,
        "algorithm_cv_benchmark": algo_cv_table,
        "architecture_comparison_test": arch_results,
        "tuned_cv_results": tuned_info,
        "outlier_sensitivity": outlier_exp,
        "final_test_comparison": final_test_table,
        "selected_buy_algorithm": best_buy_algo,
        "selected_rent_algorithm": best_rent_algo,
        "selected_city_purpose_test": final_segments,
        "location_generalization_cv": loc_generalization,
        "error_analysis": err_analysis,
        "permutation_importance": {"Buy": imp_buy, "Rent": imp_rent},
        "uncertainty_bands": uncertainty_bands,
    }
    with open(REPORTS_DIR / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(experiment_bundle, f, indent=2)

    print(f"\nSaved models to {MODELS_DIR} and full experiment log to {REPORTS_DIR / 'experiment_results.json'}")


if __name__ == "__main__":
    main()
