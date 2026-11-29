"""
Stage 1 Dataset Audit script for property_dataset_lahore_karachi.csv.

Independently verifies dimensions, schema, missingness, duplicates,
distributions, location hierarchy, price/area consistency, and segment behavior.

"""

from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_CANDIDATES = [
    ROOT_DIR / "data" / "property_dataset_lahore_karachi.csv",
    ROOT_DIR / "property_dataset_lahore_karachi.csv",
]


def resolve_dataset_path() -> Path:
    for path in DATA_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError("Could not find property_dataset_lahore_karachi.csv")


def parse_price_text_to_pkr(val: object) -> float | None:

    """Parse human-readable Zameen price strings (e.g. '4.25 Crore', '85 Lakh', '1.5 Lac', '65 Thousand')."""
    
    if pd.isna(val):
        return None
    s = str(val).strip().replace(",", "")
    # Remove currency prefix if present
    s = re.sub(r"^(PKR|Rs\.?)\s*", "", s, flags=re.IGNORECASE)
    m = re.match(r"^([0-9]*\.?[0-9]+)\s*([A-Za-z]+)?$", s)
    if not m:
        return None
    num = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit in ("", "pkr"):
        return num
    if unit in ("thousand", "k"):
        return num * 1_000
    if unit in ("lakh", "lac", "lakhs", "lacs"):
        return num * 100_000
    if unit in ("crore", "crores", "cr"):
        return num * 10_000_000
    if unit in ("arab",):
        return num * 1_000_000_000
    return None


def parse_size_text_to_sqft(val: object) -> tuple[float | None, str | None]:
    """Parse size text like '10 Marla', '1 Kanal', '240 Sq. Yd.'."""
    if pd.isna(val):
        return None, None
    s = str(val).strip().replace(",", "")
    m = re.match(r"^([0-9]*\.?[0-9]+)\s*(.+)$", s)
    if not m:
        return None, None
    num = float(m.group(1))
    unit = m.group(2).strip()
    u_low = unit.lower()
    if "marla" in u_low:
        return num * 272.25, "Marla"
    if "kanal" in u_low:
        return num * 20.0 * 272.25, "Kanal"
    if "sq. yd" in u_low or "sq yd" in u_low or "yard" in u_low:
        return num * 9.0, "Sq. Yd."
    if "sq. ft" in u_low or "sqft" in u_low or "sq ft" in u_low:
        return num, "Sq. Ft."
    return None, unit


def run_audit() -> None:
    csv_path = resolve_dataset_path()
    df = pd.read_csv(csv_path)

    print("=" * 80)
    print(f"DATASET PATH: {csv_path}")
    print(f"SHAPE: {df.shape[0]} rows x {df.shape[1]} columns")
    print("=" * 80)

    print("\n--- COLUMNS & DTYPES ---")
    for idx, col in enumerate(df.columns, 1):
        non_null = int(df[col].notna().sum())
        nulls = int(df[col].isna().sum())
        nunique = int(df[col].nunique(dropna=True))
        sample = df[col].dropna().iloc[0] if non_null > 0 else None
        print(f"{idx:2d}. {col:16s} | dtype={str(df[col].dtype):8s} | missing={nulls:4d} ({nulls/len(df)*100:5.2f}%) | nunique={nunique:5d} | sample={repr(sample)[:60]}")

    # Check whitespace/empty strings in object columns
    print("\n--- WHITESPACE / EMPTY / PLACEHOLDER CHECK IN OBJECT COLUMNS ---")
    for col in df.select_dtypes(include=["object", "string"]).columns:
        s = df[col].dropna().astype(str)
        empty_ws = int((s.str.strip() == "").sum())
        leading_trailing = int((s != s.str.strip()).sum())
        multi_space = int(s.str.contains(r"\s{2,}", regex=True).sum())
        if empty_ws or leading_trailing or multi_space:
            print(f"{col}: empty_ws={empty_ws}, leading_trailing={leading_trailing}, multi_space={multi_space}")

    # Duplicates
    print("\n--- DUPLICATES ---")
    print("Exact full-row duplicates:", int(df.duplicated().sum()))
    print("Duplicate listing_id:", int(df["listing_id"].duplicated().sum()))
    dup_url_mask = df["source_url"].duplicated(keep=False)
    print("Rows involved in duplicate source_url:", int(dup_url_mask.sum()))
    print("Extra duplicate source_url count:", int(df["source_url"].duplicated().sum()))
    if dup_url_mask.any():
        print("Duplicate source_url rows:")
        print(df.loc[dup_url_mask, ["listing_id", "city", "purpose", "price_pkr", "location", "size_marla", "beds", "baths", "source_url"]].to_string())

    # Near-duplicates without ID/URL/scraped_at
    content_cols = ["city", "purpose", "price_pkr", "location", "neighbourhood", "sub_location", "beds", "baths", "size_sqft", "title"]
    near_dup_mask = df.duplicated(subset=content_cols, keep=False)
    print("Rows with identical content across core listing fields:", int(near_dup_mask.sum()))
    print("Extra duplicate content rows:", int(df.duplicated(subset=content_cols).sum()))
    if near_dup_mask.any():
        print("Sample near-duplicate groups (up to 10 rows):")
        print(df.loc[near_dup_mask, ["listing_id", "city", "purpose", "price_pkr", "location", "size_marla", "beds", "baths", "added"]].head(10).to_string())

    # Categorical distributions
    print("\n--- CITY x PURPOSE CROSS-TAB ---")
    ct_cp = pd.crosstab(df["city"], df["purpose"], margins=True)
    print(ct_cp.to_string())

    print("\n--- PROPERTY TYPE DISTRIBUTION ---")
    print(df["property_type"].value_counts(dropna=False).to_string())

    print("\n--- PROPERTY TYPE x CITY x PURPOSE ---")
    print(pd.crosstab([df["city"], df["purpose"]], df["property_type"].fillna("<MISSING>"), margins=True).to_string())

    print("\n--- CATEGORY DISTRIBUTION ---")
    print(df["category"].value_counts(dropna=False).to_string())

    print("\n--- CATEGORY x PURPOSE CONSISTENCY ---")
    print(pd.crosstab(df["category"].fillna("<MISSING>"), df["purpose"].fillna("<MISSING>"), margins=True).to_string())

    print("\n--- SOURCE_SITE DISTRIBUTION ---")
    print(df["source_site"].value_counts(dropna=False).to_string())

    print("\n--- ADDED & SCRAPED_AT SUMMARY ---")
    print("added unique:", df["added"].nunique(), "| top 10:")
    print(df["added"].value_counts(dropna=False).head(10).to_string())
    print("scraped_at unique:", df["scraped_at"].nunique(), "| min:", df["scraped_at"].min(), "| max:", df["scraped_at"].max())

    # Price validation
    print("\n--- PRICE VALIDATION ---")
    print("price_pkr numeric dtype:", pd.api.types.is_numeric_dtype(df["price_pkr"]))
    print("price_pkr <= 0:", int((df["price_pkr"] <= 0).sum()))
    parsed_price = df["price"].apply(parse_price_text_to_pkr)
    unparsed_price = int(parsed_price.isna().sum())
    print("Unparsed price text strings:", unparsed_price)
    if unparsed_price > 0:
        print("Sample unparsed price strings:", df.loc[parsed_price.isna(), "price"].head(10).tolist())
    diff = (df["price_pkr"] - parsed_price).abs()
    rel_diff = diff / df["price_pkr"].replace(0, np.nan)
    mismatch_mask = rel_diff > 0.01
    print("price vs price_pkr mismatches (>1%):", int(mismatch_mask.sum()))
    if mismatch_mask.any():
        print(df.loc[mismatch_mask, ["listing_id", "city", "purpose", "price", "price_pkr"]].head(10).to_string())

    print("\n--- PRICE_PKR BY SEGMENT (CITY + PURPOSE) ---")
    for (city, purpose), grp in df.groupby(["city", "purpose"]):
        q = grp["price_pkr"].quantile([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
        print(f"\n[{city} - {purpose}] n={len(grp)} | mean={grp['price_pkr'].mean():,.0f} | std={grp['price_pkr'].std():,.0f}")
        for k, v in q.items():
            print(f"  p{int(k*100):02d}: {v:,.0f}")
        print("  Smallest 3:", grp.nsmallest(3, "price_pkr")[["listing_id", "price", "price_pkr", "size", "beds", "baths", "location"]].to_dict("records"))
        print("  Largest 3:", grp.nlargest(3, "price_pkr")[["listing_id", "price", "price_pkr", "size", "beds", "baths", "location"]].to_dict("records"))

    # Area validation
    print("\n--- AREA VALIDATION (size, size_marla, size_sqft) ---")
    print("size_marla <= 0:", int((df["size_marla"] <= 0).sum()), "| NaN:", int(df["size_marla"].isna().sum()))
    print("size_sqft <= 0:", int((df["size_sqft"] <= 0).sum()), "| NaN:", int(df["size_sqft"].isna().sum()))
    ratio = df["size_sqft"] / df["size_marla"].replace(0, np.nan)
    print("size_sqft / size_marla summary:")
    print(ratio.describe().to_string())
    non_272 = df[(ratio - 272.25).abs() > 0.5]
    print("Rows where size_sqft / size_marla != 272.25 (tol 0.5):", len(non_272))
    if len(non_272) > 0:
        print(non_272[["listing_id", "city", "size", "size_marla", "size_sqft"]].head(10).to_string())

    parsed_sizes = df["size"].apply(parse_size_text_to_sqft)
    df["_parsed_sqft"] = [x[0] for x in parsed_sizes]
    df["_size_unit"] = [x[1] for x in parsed_sizes]
    print("\nSize unit breakdown from `size` text:")
    print(df["_size_unit"].value_counts(dropna=False).to_string())
    print("\nSize unit breakdown by city:")
    print(pd.crosstab(df["city"], df["_size_unit"].fillna("<UNPARSED>"), margins=True).to_string())

    sqft_diff = (df["size_sqft"] - df["_parsed_sqft"]).abs()
    size_mismatch = sqft_diff > 5.0
    print("Rows where size_sqft differs from parsed `size` text (>5 sqft):", int(size_mismatch.sum()))
    if size_mismatch.any():
        print(df.loc[size_mismatch, ["listing_id", "city", "size", "size_marla", "size_sqft", "_parsed_sqft"]].head(15).to_string())

    print("\nsize_marla quantiles across dataset:")
    print(df["size_marla"].quantile([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]).to_string())
    print("Extreme small size_marla (<1):", int((df["size_marla"] < 1).sum()))
    print("Extreme large size_marla (>100):", int((df["size_marla"] > 100).sum()))
    if (df["size_marla"] < 1).any():
        print("Small <1 Marla samples:")
        print(df.loc[df["size_marla"] < 1, ["listing_id", "city", "purpose", "price_pkr", "size", "size_marla", "size_sqft", "beds", "baths", "title"]].head(10).to_string())
    if (df["size_marla"] > 100).any():
        print("Large >100 Marla samples:")
        print(df.loc[df["size_marla"] > 100, ["listing_id", "city", "purpose", "price_pkr", "size", "size_marla", "size_sqft", "beds", "baths", "title"]].head(10).to_string())

    # Beds and Baths
    print("\n--- BEDS & BATHS DISTRIBUTIONS ---")
    print("Beds value counts (incl NaN):")
    print(df["beds"].value_counts(dropna=False).sort_index().to_string())
    print("\nBaths value counts (incl NaN):")
    print(df["baths"].value_counts(dropna=False).sort_index().to_string())

    print("\nMissingness by City x Purpose:")
    miss_seg = df.groupby(["city", "purpose"])[["neighbourhood", "beds", "baths", "property_type"]].apply(lambda g: g.isna().sum())
    print(miss_seg.to_string())

    # Locations & hierarchy
    print("\n--- LOCATION HIERARCHY ANALYSIS ---")
    for col in ["city", "neighbourhood", "sub_location", "location"]:
        print(f"{col}: unique={df[col].nunique(dropna=True)}, missing={df[col].isna().sum()}")

    # Check if location is structured like "Sub-location, Neighbourhood, City"
    loc_parts = df["location"].astype(str).str.split(",").apply(len)
    print("Comma-separated part counts in `location`:", loc_parts.value_counts().sort_index().to_dict())
    print("Sample locations (10):", df["location"].head(10).tolist())

    # Check case/whitespace variants
    for col in ["location", "neighbourhood", "sub_location"]:
        s = df[col].dropna().astype(str)
        raw_n = s.nunique()
        norm_n = s.str.strip().str.lower().str.replace(r"\s+", " ", regex=True).nunique()
        print(f"{col} case/whitespace collapsed duplicates: raw={raw_n} -> norm={norm_n} (diff={raw_n - norm_n})")

    # Check same location or neighbourhood appearing in multiple cities
    nb_cities = df.dropna(subset=["neighbourhood"]).groupby("neighbourhood")["city"].nunique()
    print("Neighbourhoods appearing in both cities:", nb_cities[nb_cities > 1].index.tolist())
    loc_cities = df.groupby("location")["city"].nunique()
    print("Exact locations appearing in both cities:", loc_cities[loc_cities > 1].index.tolist())

    # Location cardinality per city
    for city, grp in df.groupby("city"):
        print(f"\n[{city}] n={len(grp)} | unique locations={grp['location'].nunique()} | unique neighbourhoods={grp['neighbourhood'].nunique(dropna=True)} | unique sub_locations={grp['sub_location'].nunique(dropna=True)}")
        loc_counts = grp["location"].value_counts()
        print(f"  Locations with 1 listing: {(loc_counts == 1).sum()} / {len(loc_counts)}")
        print(f"  Locations with <5 listings: {(loc_counts < 5).sum()} / {len(loc_counts)}")
        print("  Top 10 neighbourhoods:")
        print(grp["neighbourhood"].value_counts(dropna=False).head(10).to_string())

    # Price per Marla analysis
    print("\n--- PRICE PER MARLA BY SEGMENT ---")
    df["_ppm"] = df["price_pkr"] / df["size_marla"].replace(0, np.nan)
    for (city, purpose), grp in df.groupby(["city", "purpose"]):
        q = grp["_ppm"].quantile([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
        print(f"\n[{city} - {purpose}] Price/Marla:")
        for k, v in q.items():
            print(f"  p{int(k*100):02d}: {v:,.0f}")

    # Title keywords inspection (especially rent vs portion/floor)
    print("\n--- TITLE KEYWORD INSPECTION ---")
    keywords = ["portion", "upper", "lower", "ground", "basement", "brand new", "furnished", "corner", "commercial", "flat", "apartment", "plot"]
    for purpose, grp in df.groupby("purpose"):
        t = grp["title"].fillna("").str.lower()
        counts = {kw: int(t.str.contains(r"\b" + re.escape(kw) + r"\b", regex=True).sum()) for kw in keywords}
        print(f"[{purpose}] n={len(grp)}: {counts}")

    # Missing property_type inspection
    print("\n--- MISSING PROPERTY_TYPE DETAILS (n=41) ---")
    pt_miss = df[df["property_type"].isna()]
    for r in pt_miss.itertuples():
        print(f"  {r.listing_id} | {r.city} | {r.purpose} | {r.category} | {r.size} | {r.price} | {r.title[:70]}")

    # Segment numerical correlations
    print("\n--- SEGMENT CORRELATIONS WITH PRICE_PKR & LOG(PRICE_PKR) ---")
    for (c, p), g in df.groupby(["city", "purpose"]):
        c_sqft = g["size_sqft"].corr(g["price_pkr"])
        c_log = np.log(g["size_sqft"]).corr(np.log(g["price_pkr"]))
        c_beds = g["beds"].corr(np.log(g["price_pkr"]))
        c_baths = g["baths"].corr(np.log(g["price_pkr"]))
        print(f"  {c:7s} {p:4s}: r(sqft,price)={c_sqft:.4f} | r(log_sqft,log_price)={c_log:.4f} | r(beds,log_price)={c_beds:.4f} | r(baths,log_price)={c_baths:.4f}")


if __name__ == "__main__":
    run_audit()
