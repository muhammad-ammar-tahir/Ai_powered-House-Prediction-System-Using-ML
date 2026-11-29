"""Stage 2 Reproducible Data Preprocessing & Leakage-Safe Splitting Module.

Provides deterministic cleaning, validation, location normalization,
outlier flagging, duplicate-group assignment, and sklearn-compatible
preprocessing pipelines fitted strictly on training data.

"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SQFT_PER_MARLA = 272.25
SQFT_PER_KANAL = 20.0 * SQFT_PER_MARLA  # 5445.0
SQFT_PER_SQYD = 9.0

VALID_CITIES = ("Lahore", "Karachi")
VALID_PURPOSES = ("Buy", "Rent")

LEAKAGE_AND_ID_COLUMNS = (
    "listing_id",
    "price",
    "size",
    "source_url",
    "source_site",
    "added",
    "scraped_at",
    "category",
    "title",
)

CORE_INPUT_COLUMNS = (
    "city",
    "purpose",
    "location",
    "neighbourhood",
    "sub_location",
    "beds",
    "baths",
    "size_sqft",
    "property_type",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = ROOT_DIR / "data" / "property_dataset_lahore_karachi.csv"
FALLBACK_DATASET_PATH = ROOT_DIR / "property_dataset_lahore_karachi.csv"


def resolve_dataset_path(path: str | Path | None = None) -> Path:
    """Resolve dataset path cleanly across project root or data/ subdirectory."""
    if path is not None:
        p = Path(path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Dataset not found at {p}")
    for candidate in (DEFAULT_DATASET_PATH, FALLBACK_DATASET_PATH):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not locate property_dataset_lahore_karachi.csv")


def normalize_text(value: object) -> str | None:
    """Collapse repeated whitespace and strip ends; preserve None/NaN as None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = re.sub(r"\s+", " ", str(value).strip())
    return text if text else None


def normalize_neighbourhood_token(value: object) -> str | None:
    """Normalize known casing variants in neighbourhood names."""
    text = normalize_text(value)
    if text is None:
        return None
    # Audit revealed 'Wapda Town' vs 'WAPDA Town' casing split
    if text.lower() == "wapda town":
        return "Wapda Town"
    return text


def marla_to_sqft(marla: float) -> float:
    return float(marla) * SQFT_PER_MARLA


def sqft_to_marla(sqft: float) -> float:
    return float(sqft) / SQFT_PER_MARLA


def format_pkr_lakh_crore(amount_pkr: float) -> str:
    """Format a PKR amount into human-readable Lakh / Crore / Arab / Thousand strings."""
    if amount_pkr < 0:
        return f"-{format_pkr_lakh_crore(-amount_pkr)}"
    if amount_pkr >= 1_000_000_000:
        return f"PKR {amount_pkr / 1_000_000_000:.2f} Arab"
    if amount_pkr >= 10_000_000:
        return f"PKR {amount_pkr / 10_000_000:.2f} Crore"
    if amount_pkr >= 100_000:
        return f"PKR {amount_pkr / 100_000:.2f} Lakh"
    if amount_pkr >= 1_000:
        return f"PKR {amount_pkr / 1_000:.1f} Thousand"
    return f"PKR {amount_pkr:,.0f}"


def validate_numeric_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and coerce core numeric columns without mutating input frame."""
    out = df.copy()
    if "price_pkr" in out.columns:
        out["price_pkr"] = pd.to_numeric(out["price_pkr"], errors="coerce")
        invalid_price = out["price_pkr"].isna() | (out["price_pkr"] <= 0)
        if invalid_price.any():
            raise ValueError(f"Found {int(invalid_price.sum())} invalid non-positive/NaN price_pkr rows")

    if "size_sqft" in out.columns:
        out["size_sqft"] = pd.to_numeric(out["size_sqft"], errors="coerce")
        invalid_sqft = out["size_sqft"].isna() | (out["size_sqft"] <= 0)
        if invalid_sqft.any():
            raise ValueError(f"Found {int(invalid_sqft.sum())} invalid non-positive/NaN size_sqft rows")

    if "size_marla" in out.columns:
        out["size_marla"] = pd.to_numeric(out["size_marla"], errors="coerce")
        invalid_marla = out["size_marla"].isna() | (out["size_marla"] <= 0)
        if invalid_marla.any():
            raise ValueError(f"Found {int(invalid_marla.sum())} invalid non-positive/NaN size_marla rows")

    for col in ("beds", "baths"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out.loc[out[col] <= 0, col] = np.nan

    return out


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, leakage-free row-level cleaning and normalization.

    Note: No statistics (medians, means, frequencies, target encodings) are
    computed across rows here — those are fitted strictly inside sklearn
    pipelines on training splits.
    """
    cleaned = validate_numeric_bounds(df)

    # Normalize categorical strings
    cleaned["city"] = cleaned["city"].apply(normalize_text)
    cleaned["purpose"] = cleaned["purpose"].apply(normalize_text)
    cleaned["location"] = cleaned["location"].apply(normalize_text)
    cleaned["sub_location"] = cleaned["sub_location"].apply(normalize_text)
    cleaned["neighbourhood"] = cleaned["neighbourhood"].apply(normalize_neighbourhood_token)

    # Deterministic row-level fill: all 73 missing neighbourhoods have single-part locations
    missing_nb = cleaned["neighbourhood"].isna()
    cleaned.loc[missing_nb, "neighbourhood"] = (
        cleaned.loc[missing_nb, "sub_location"]
        .fillna(cleaned.loc[missing_nb, "location"])
        .fillna("Unknown")
    )

    # Explicit 'Unknown' category for the 41 missing property_type rows
    if "property_type" in cleaned.columns:
        cleaned["property_type"] = cleaned["property_type"].apply(normalize_text).fillna("Unknown")
    else:
        cleaned["property_type"] = "House"

    # Recompute canonical size_marla cleanly from size_sqft when missing
    if "size_marla" not in cleaned.columns and "size_sqft" in cleaned.columns:
        cleaned["size_marla"] = cleaned["size_sqft"] / SQFT_PER_MARLA

    # City-conditioned hierarchical location keys (prevents Lahore vs Karachi DHA collisions)
    cleaned["city_neighbourhood"] = cleaned["city"] + "__" + cleaned["neighbourhood"]
    cleaned["city_sub_location"] = cleaned["city"] + "__" + cleaned["sub_location"]
    cleaned["city_location"] = cleaned["city"] + "__" + cleaned["location"]

    # Segment identifier for stratified evaluation & diagnostics
    cleaned["segment"] = cleaned["city"] + " " + cleaned["purpose"]

    # Diagnostic columns for EDA / outlier analysis (NOT passed to ML feature matrix)
    if "price_pkr" in cleaned.columns:
        cleaned["price_per_sqft"] = cleaned["price_pkr"] / cleaned["size_sqft"]
        cleaned["price_per_marla"] = cleaned["price_pkr"] / (cleaned["size_sqft"] / SQFT_PER_MARLA)
        cleaned["log_price_pkr"] = np.log1p(cleaned["price_pkr"])

    return cleaned


def assign_dedup_group_ids(df: pd.DataFrame) -> pd.Series:
    """Assign deterministic group IDs linking duplicate URLs and near-duplicate listings.

    Listings sharing identical core attributes or identical source_url receive the
    same group ID so group-aware train/test splitting prevents data leakage.
    """
    title_norm = (
        df["title"].fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
        if "title" in df.columns
        else pd.Series("", index=df.index)
    )
    sig = (
        df["city"].astype(str)
        + "|"
        + df["purpose"].astype(str)
        + "|"
        + df["price_pkr"].astype(str)
        + "|"
        + df["location"].astype(str)
        + "|"
        + df["size_sqft"].round(1).astype(str)
        + "|"
        + df["beds"].fillna(-1).astype(str)
        + "|"
        + df["baths"].fillna(-1).astype(str)
        + "|"
        + title_norm
    )
    # Also link rows sharing source_url even if title/price varied slightly
    url_map: dict[str, str] = {}
    group_labels: list[str] = []
    sig_to_gid: dict[str, str] = {}

    urls = df["source_url"].fillna("").astype(str) if "source_url" in df.columns else pd.Series("", index=df.index)
    for s, u in zip(sig, urls):
        gid = sig_to_gid.get(s)
        if gid is None and u:
            gid = url_map.get(u)
        if gid is None:
            gid = f"grp_{len(sig_to_gid)}"
        sig_to_gid[s] = gid
        if u:
            url_map[u] = gid
        group_labels.append(gid)

    return pd.Series(group_labels, index=df.index, name="dedup_group_id")


def flag_outliers_iqr_and_domain(df: pd.DataFrame) -> pd.DataFrame:
    """Return boolean outlier diagnostic flags per segment without deleting rows."""
    flags = pd.DataFrame(index=df.index)
    flags["extreme_area_gt100_marla"] = (df["size_sqft"] / SQFT_PER_MARLA) > 100.0

    title_low = df["title"].fillna("").str.lower() if "title" in df.columns else pd.Series("", index=df.index)
    flags["commercial_or_industrial_title"] = title_low.str.contains(
        r"\b(?:commercial|industrial|warehouse|shed|factory|school|college|office use)\b",
        regex=True,
    )
    flags["portion_title"] = title_low.str.contains(r"\b(?:upper portion|lower portion|portion)\b", regex=True)
    flags["non_house_property_type"] = df["property_type"] != "House"

    # Segment-wise log-price IQR flags (k=2.0 conservative fence for extreme anomalies)
    log_price_outlier = pd.Series(False, index=df.index)
    ppm_outlier = pd.Series(False, index=df.index)
    if "price_pkr" in df.columns:
        for _, grp in df.groupby(["city", "purpose"]):
            lp = np.log(grp["price_pkr"])
            q1, q3 = lp.quantile(0.25), lp.quantile(0.75)
            iqr = q3 - q1
            log_price_outlier.loc[grp.index] = (lp < q1 - 2.0 * iqr) | (lp > q3 + 2.0 * iqr)

            lppm = np.log(grp["price_per_marla"])
            pq1, pq3 = lppm.quantile(0.25), lppm.quantile(0.75)
            piqr = pq3 - pq1
            ppm_outlier.loc[grp.index] = (lppm < pq1 - 2.0 * piqr) | (lppm > pq3 + 2.0 * piqr)

    flags["segment_log_price_outlier"] = log_price_outlier
    flags["segment_log_ppm_outlier"] = ppm_outlier
    return flags


def split_train_test_group_aware(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform segment-stratified, duplicate-group-aware train/test split.

    Ensures every (city, purpose) segment receives ~test_size test rows while
    preventing near-duplicate listings from appearing in both train and test.
    """
    groups = assign_dedup_group_ids(df)
    train_indices: list[int] = []
    test_indices: list[int] = []

    for (_, _), grp in df.groupby(["city", "purpose"], sort=True):
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        sub_groups = groups.loc[grp.index]
        tr_pos, te_pos = next(splitter.split(grp, groups=sub_groups))
        train_indices.extend(grp.index[tr_pos].tolist())
        test_indices.extend(grp.index[te_pos].tolist())

    train_df = df.loc[sorted(train_indices)].copy()
    test_df = df.loc[sorted(test_indices)].copy()
    return train_df, test_df


def build_baseline_preprocessor(
    numeric_features: Iterable[str] = ("size_sqft", "beds", "baths"),
    categorical_features: Iterable[str] = ("city", "purpose", "city_neighbourhood", "property_type"),
    min_frequency: int = 3,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Create an unfitted ColumnTransformer for leakage-free training inside Pipeline."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(numeric_features)),
            ("cat", cat_pipe, list(categorical_features)),
        ],
        remainder="drop",
    )


def load_and_clean_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the CSV dataset and apply deterministic cleaning."""
    csv_path = resolve_dataset_path(path)
    raw_df = pd.read_csv(csv_path)
    return clean_dataset(raw_df)
