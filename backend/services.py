"""
Business services: dataset catalog, explainable search, recommendations & prediction.

"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.config import DATA_PATH, FALLBACK_DATA_PATH, MODELS_DIR
from backend.schemas import (
    PredictRequest,
    PropertyCard,
    SearchRelaxationHint,
    SearchRequest,
)
from src.inference import PropertyPricePredictor, convert_area_to_sqft
from src.preprocessing import (
    SQFT_PER_MARLA,
    clean_dataset,
    format_pkr_lakh_crore,
)


logger = logging.getLogger("propertyai.services")

HISTORICAL_NOTICE = (
    "Listings shown come from an offline Zameen.com snapshot scraped between "
    "2026-11-21 and 2026-11-27. Prices reflect historical asking rates, not live availability."
)

PREDICTION_DISCLAIMER = (
    "This AI estimate is generated from historical Zameen.com asking prices and statistical patterns. "
    "It is an indicative guide only and is NOT a guaranteed market valuation or formal appraisal."
)


def _row_to_card(
    row: pd.Series,
    *,
    match_type: str | None = None,
    relevance_score: float | None = None,
    match_reasons: list[str] | None = None,
    price_diff_pkr: float | None = None,
    price_diff_pct: float | None = None,
) -> PropertyCard:
    return PropertyCard(
        listing_id=int(row["listing_id"]),
        title=str(row["title"]),
        city=str(row["city"]),
        purpose=str(row["purpose"]),
        property_type=str(row["property_type"]),
        price=str(row["price"]),
        price_pkr=int(row["price_pkr"]),
        location=str(row["location"]),
        neighbourhood=str(row["neighbourhood"]),
        sub_location=str(row["sub_location"]),
        beds=None if pd.isna(row["beds"]) else int(row["beds"]),
        baths=None if pd.isna(row["baths"]) else int(row["baths"]),
        size=str(row["size"]),
        size_marla=round(float(row["size_marla"]), 2),
        size_sqft=round(float(row["size_sqft"]), 1),
        added=str(row["added"]),
        scraped_at=str(row["scraped_at"]),
        source_url=str(row["source_url"]),
        source_site=str(row["source_site"]),
        match_type=match_type,
        relevance_score=round(float(relevance_score), 4) if relevance_score is not None else None,
        match_reasons=match_reasons or [],
        price_diff_pkr=round(float(price_diff_pkr), 0) if price_diff_pkr is not None else None,
        price_diff_pct=round(float(price_diff_pct), 1) if price_diff_pct is not None else None,
    )


class PropertyAIService:
    """Central service holding in-memory catalog and preloaded ML models."""

    def __init__(
        self,
        data_path: Path | None = None,
        models_dir: Path | None = None,
    ) -> None:
        resolved_data = data_path or (DATA_PATH if DATA_PATH.exists() else FALLBACK_DATA_PATH)
        if not resolved_data.exists():
            raise FileNotFoundError(f"Dataset file not found at {resolved_data}")

        logger.info("Loading dataset from %s", resolved_data)
        raw_df = pd.read_csv(resolved_data)
        self.df = clean_dataset(raw_df)
        self.df["location_low"] = self.df["location"].str.lower()
        self.df["neighbourhood_low"] = self.df["neighbourhood"].str.lower()
        self.df["sub_location_low"] = self.df["sub_location"].str.lower()
        self._by_listing_id = self.df.set_index("listing_id", drop=False)

        logger.info("Loading ML pipelines from %s", models_dir or MODELS_DIR)
        self.predictor = PropertyPricePredictor(models_dir=models_dir or MODELS_DIR)

    # ------------------------------------------------------------------
    # Metadata & Locations
    # ------------------------------------------------------------------
    def get_health(self) -> dict[str, Any]:
        avail = self.predictor.availability_status()
        all_ok = all(avail.values()) and len(self.df) > 0
        return {
            "status": "ok" if all_ok else "degraded",
            "dataset_loaded": len(self.df) > 0,
            "total_listings": int(len(self.df)),
            "models_loaded": avail,
            "model_errors": self.predictor.load_errors,
        }

    def get_metadata(self) -> dict[str, Any]:
        price_bounds: dict[str, dict[str, int]] = {}
        for purpose in ("Buy", "Rent"):
            sub = self.df[self.df["purpose"] == purpose]
            price_bounds[purpose] = {
                "min": int(sub["price_pkr"].min()),
                "median": int(sub["price_pkr"].median()),
                "p95": int(sub["price_pkr"].quantile(0.95)),
                "max": int(sub["price_pkr"].max()),
            }

        seg_counts = self.df.groupby(["city", "purpose"]).size().to_dict()
        segments = {f"{c} {p}": int(cnt) for (c, p), cnt in seg_counts.items()}

        return {
            "supported_cities": ["Lahore", "Karachi"],
            "supported_purposes": ["Buy", "Rent"],
            "supported_property_types": ["House"],
            "property_type_note": (
                "99.27% (5,602 / 5,643) of records are Houses; 41 records have unspecified property_type. "
                "Apartments, plots, and commercial properties are not advertised as supported."
            ),
            "supported_area_units": ["Marla", "Sq. Ft.", "Kanal", "Sq. Yd."],
            "conversion_standard": "1 Marla = 272.25 Sq. Ft. | 1 Kanal = 20 Marla (5,445 Sq. Ft.) | 1 Sq. Yd. = 9 Sq. Ft.",
            "available_filters": {
                "beds_options": sorted(int(x) for x in self.df["beds"].dropna().unique()),
                "baths_options": sorted(int(x) for x in self.df["baths"].dropna().unique()),
                "area_marla_min": round(float(self.df["size_marla"].min()), 1),
                "area_marla_max": round(float(self.df["size_marla"].max()), 1),
                "price_bounds_pkr": price_bounds,
                "sort_options": ["relevance", "price_asc", "price_desc", "area_desc"],
            },
            "dataset_summary": {
                "total_records": int(len(self.df)),
                "segment_counts": segments,
                "unique_neighbourhoods": int(self.df["neighbourhood"].nunique()),
                "unique_locations": int(self.df["location"].nunique()),
                "scrape_window": "2026-11-21 to 2026-11-27 PKT",
                "source_site": "zameen.com",
            },
            "model_availability": self.predictor.availability_status(),
            "model_metadata": self.predictor.metadata,
            "historical_notice": HISTORICAL_NOTICE,
        }

    def get_locations(
        self,
        city: str | None = None,
        neighbourhood: str | None = None,
        query: str | None = None,
    ) -> dict[str, Any]:
        sub = self.df
        if city:
            sub = sub[sub["city"].str.lower() == city.strip().lower()]

        nb_agg = (
            sub.groupby(["city", "neighbourhood"])
            .agg(count=("listing_id", "count"))
            .reset_index()
            .sort_values(["city", "count", "neighbourhood"], ascending=[True, False, True])
        )
        neighbourhoods = [
            {"city": r["city"], "neighbourhood": r["neighbourhood"], "count": int(r["count"])}
            for _, r in nb_agg.iterrows()
        ]

        loc_sub = sub
        if neighbourhood:
            loc_sub = loc_sub[loc_sub["neighbourhood_low"] == neighbourhood.strip().lower()]
        if query:
            q = query.strip().lower()
            loc_sub = loc_sub[
                loc_sub["location_low"].str.contains(q, regex=False)
                | loc_sub["neighbourhood_low"].str.contains(q, regex=False)
            ]

        loc_agg = (
            loc_sub.groupby(["city", "location", "neighbourhood", "sub_location"])
            .agg(count=("listing_id", "count"))
            .reset_index()
            .sort_values(["count", "location"], ascending=[False, True])
        )
        locations = [
            {
                "city": r["city"],
                "location": r["location"],
                "neighbourhood": r["neighbourhood"],
                "sub_location": r["sub_location"],
                "count": int(r["count"]),
            }
            for _, r in loc_agg.iterrows()
        ]
        return {
            "city_filter": city,
            "neighbourhood_filter": neighbourhood,
            "total_neighbourhoods": len(neighbourhoods),
            "total_locations": len(locations),
            "neighbourhoods": neighbourhoods,
            "locations": locations,
        }

    def get_featured_and_latest(self, limit: int = 6) -> dict[str, Any]:
        """Return real actual dataset listings for homepage sections (never fabricated)."""
        # Featured: balanced mix across Lahore/Karachi & Buy/Rent with complete beds/baths
        complete = self.df[self.df["beds"].notna() & self.df["baths"].notna() & (self.df["property_type"] == "House")]
        featured_rows = []
        for city, purpose in (("Lahore", "Buy"), ("Karachi", "Buy"), ("Lahore", "Rent"), ("Karachi", "Rent")):
            seg = complete[(complete["city"] == city) & (complete["purpose"] == purpose)]
            # Pick representative mid-to-upper residential listings near 10-20 Marla
            med_price = seg["price_pkr"].median()
            seg = seg.assign(_dist=(seg["price_pkr"] - med_price).abs()).sort_values("_dist")
            featured_rows.append(seg.head(max(1, limit // 4 + 1)))
        featured_df = pd.concat(featured_rows).drop_duplicates("listing_id").head(limit)

        # Latest: sorted by most recent scraped_at and smallest 'added' unit (minutes/hours ago)
        def recency_rank(added_str: str) -> int:
            s = str(added_str).lower()
            if "minute" in s:
                return 0
            if "hour" in s:
                return 1
            if "day" in s:
                return 2
            if "week" in s:
                return 3
            return 4

        latest_df = (
            complete.assign(_rec=complete["added"].apply(recency_rank))
            .sort_values(["scraped_at", "_rec"], ascending=[False, True])
            .head(limit)
        )

        return {
            "featured": [_row_to_card(r) for _, r in featured_df.iterrows()],
            "latest": [_row_to_card(r) for _, r in latest_df.iterrows()],
            "historical_notice": HISTORICAL_NOTICE,
        }

    # ------------------------------------------------------------------
    # Feature A — Budget-Based Property Search & Explainable Ranking
    # ------------------------------------------------------------------
    def search_properties(self, req: SearchRequest) -> dict[str, Any]:
        seg_df = self.df[(self.df["purpose"] == req.purpose) & (self.df["city"] == req.city)].copy()
        if len(seg_df) == 0:
            return {
                "status": "no_results",
                "total_exact_matches": 0,
                "total_near_matches": 0,
                "showing_near_matches": False,
                "message": f"No listings found for {req.purpose} in {req.city}.",
                "historical_notice": HISTORICAL_NOTICE,
                "exact_matches": [],
                "near_matches": [],
                "relaxation_hints": [],
            }

        # Target area in marla if user specified single area_value
        target_marla: float | None = None
        min_marla = req.min_area_marla
        max_marla = req.max_area_marla
        if req.area_value is not None:
            target_marla = convert_area_to_sqft(req.area_value, req.area_unit) / SQFT_PER_MARLA
            if min_marla is None and max_marla is None:
                min_marla = target_marla * 0.85
                max_marla = target_marla * 1.15

        loc_q = req.location.strip().lower() if req.location else None
        nb_q = req.neighbourhood.strip().lower() if req.neighbourhood else None

        # Evaluate exact criteria masks
        m_min_p = seg_df["price_pkr"] >= req.min_price if req.min_price is not None else pd.Series(True, index=seg_df.index)
        m_max_p = seg_df["price_pkr"] <= req.max_price if req.max_price is not None else pd.Series(True, index=seg_df.index)
        m_budget = m_min_p & m_max_p

        if loc_q:
            m_loc = (
                seg_df["location_low"].str.contains(loc_q, regex=False)
                | seg_df["sub_location_low"].str.contains(loc_q, regex=False)
                | seg_df["neighbourhood_low"].str.contains(loc_q, regex=False)
            )
        elif nb_q:
            m_loc = seg_df["neighbourhood_low"].str.contains(nb_q, regex=False) | seg_df["location_low"].str.contains(nb_q, regex=False)
        else:
            m_loc = pd.Series(True, index=seg_df.index)

        m_beds = (seg_df["beds"] >= req.beds) if req.beds is not None else pd.Series(True, index=seg_df.index)
        m_baths = (seg_df["baths"] >= req.baths) if req.baths is not None else pd.Series(True, index=seg_df.index)
        m_area_min = (seg_df["size_marla"] >= min_marla) if min_marla is not None else pd.Series(True, index=seg_df.index)
        m_area_max = (seg_df["size_marla"] <= max_marla) if max_marla is not None else pd.Series(True, index=seg_df.index)
        m_area = m_area_min & m_area_max

        exact_mask = m_budget & m_loc & m_beds & m_baths & m_area
        exact_df = seg_df[exact_mask].copy()

        def score_and_sort(cand_df: pd.DataFrame, is_exact: bool) -> list[PropertyCard]:
            if len(cand_df) == 0:
                return []

            cards: list[PropertyCard] = []
            mid_budget = None
            if req.min_price is not None and req.max_price is not None:
                mid_budget = 0.5 * (req.min_price + req.max_price)
            elif req.max_price is not None:
                mid_budget = req.max_price * 0.85
            elif req.min_price is not None:
                mid_budget = req.min_price * 1.15

            for _, r in cand_df.iterrows():
                reasons: list[str] = [f"Matches {req.purpose} in {req.city}"]
                score = 0.30  # base city + purpose match

                # 1. Budget score (0.25)
                p = float(r["price_pkr"])
                in_min = req.min_price is None or p >= req.min_price
                in_max = req.max_price is None or p <= req.max_price
                if in_min and in_max:
                    if mid_budget and mid_budget > 0:
                        closeness = max(0.0, 1.0 - abs(p - mid_budget) / max(mid_budget, 1.0))
                        score += 0.15 + 0.10 * closeness
                    else:
                        score += 0.25
                    if req.min_price is not None or req.max_price is not None:
                        reasons.append("Within budget")
                else:
                    if req.max_price is not None and p > req.max_price:
                        over_pct = (p - req.max_price) / req.max_price * 100.0
                        score += max(0.0, 0.15 * (1.0 - over_pct / 50.0))
                        reasons.append(f"{over_pct:.1f}% above max budget")
                    elif req.min_price is not None and p < req.min_price:
                        under_pct = (req.min_price - p) / max(req.min_price, 1.0) * 100.0
                        score += max(0.0, 0.15 * (1.0 - under_pct / 50.0))
                        reasons.append(f"{under_pct:.1f}% below min budget")

                # 2. Location relevance (0.20)
                if loc_q or nb_q:
                    q_term = loc_q or nb_q or ""
                    if q_term == r["location_low"] or q_term == r["neighbourhood_low"]:
                        score += 0.20
                        reasons.append(f"Exact area match ({r['neighbourhood']})")
                    elif q_term in r["location_low"] or q_term in r["neighbourhood_low"]:
                        score += 0.16
                        reasons.append(f"Area match ({r['location']})")
                    else:
                        score += 0.02
                        reasons.append(f"Different area in {req.city} ({r['neighbourhood']})")
                else:
                    score += 0.15

                # 3. Beds & baths (0.15)
                if req.beds is not None:
                    if pd.notna(r["beds"]) and int(r["beds"]) == req.beds:
                        score += 0.08
                        reasons.append(f"Exact {req.beds} bedrooms")
                    elif pd.notna(r["beds"]) and int(r["beds"]) > req.beds:
                        score += 0.06
                        reasons.append(f"{int(r['beds'])} bedrooms (meets >= {req.beds})")
                    elif pd.notna(r["beds"]):
                        diff_b = abs(int(r["beds"]) - req.beds)
                        score += max(0.0, 0.05 - 0.02 * diff_b)
                        reasons.append(f"{int(r['beds'])} bedrooms (requested {req.beds})")
                else:
                    score += 0.07

                if req.baths is not None:
                    if pd.notna(r["baths"]) and int(r["baths"]) >= req.baths:
                        score += 0.07
                        if int(r["baths"]) == req.baths:
                            reasons.append(f"Exact {req.baths} bathrooms")
                    elif pd.notna(r["baths"]):
                        score += 0.02
                        reasons.append(f"{int(r['baths'])} bathrooms (requested {req.baths})")
                else:
                    score += 0.07

                # 4. Area similarity (0.10)
                if target_marla is not None:
                    rel_area_diff = abs(float(r["size_marla"]) - target_marla) / max(target_marla, 1.0)
                    score += max(0.0, 0.10 * (1.0 - min(rel_area_diff, 1.0)))
                    if rel_area_diff <= 0.15:
                        reasons.append(f"Area close to {target_marla:.1f} Marla")
                elif min_marla is not None or max_marla is not None:
                    in_a = (min_marla is None or r["size_marla"] >= min_marla) and (
                        max_marla is None or r["size_marla"] <= max_marla
                    )
                    score += 0.10 if in_a else 0.03
                else:
                    score += 0.08

                cards.append(
                    _row_to_card(
                        r,
                        match_type="exact_match" if is_exact else "near_match",
                        relevance_score=min(1.0, score),
                        match_reasons=reasons,
                    )
                )

            if req.sort_by == "price_asc":
                cards.sort(key=lambda c: (c.price_pkr, -(c.relevance_score or 0.0)))
            elif req.sort_by == "price_desc":
                cards.sort(key=lambda c: (-c.price_pkr, -(c.relevance_score or 0.0)))
            elif req.sort_by == "area_desc":
                cards.sort(key=lambda c: (-c.size_sqft, -(c.relevance_score or 0.0)))
            else:
                cards.sort(key=lambda c: (-(c.relevance_score or 0.0), c.price_pkr))
            return cards[: req.limit]

        exact_cards = score_and_sort(exact_df, is_exact=True)

        # Near matches: always compute helpful fallback if exact matches < 5 (or 0)
        tol = req.near_match_tolerance
        near_min_p = req.min_price * (1.0 - tol) if req.min_price is not None else None
        near_max_p = req.max_price * (1.0 + tol) if req.max_price is not None else None
        m_near_p = (
            (seg_df["price_pkr"] >= near_min_p if near_min_p is not None else pd.Series(True, index=seg_df.index))
            & (seg_df["price_pkr"] <= near_max_p if near_max_p is not None else pd.Series(True, index=seg_df.index))
        )
        m_near_beds = (
            (seg_df["beds"] >= max(1, req.beds - 1)) | seg_df["beds"].isna()
            if req.beds is not None
            else pd.Series(True, index=seg_df.index)
        )
        m_near_baths = (
            (seg_df["baths"] >= max(1, req.baths - 1)) | seg_df["baths"].isna()
            if req.baths is not None
            else pd.Series(True, index=seg_df.index)
        )
        m_near_area = pd.Series(True, index=seg_df.index)
        if min_marla is not None:
            m_near_area &= seg_df["size_marla"] >= min_marla * (1.0 - tol)
        if max_marla is not None:
            m_near_area &= seg_df["size_marla"] <= max_marla * (1.0 + tol)

        # Try keeping location first, then relax location if still empty
        near_mask_same_loc = (~exact_mask) & m_near_p & m_loc & m_near_beds & m_near_baths & m_near_area
        near_df = seg_df[near_mask_same_loc].copy()
        if len(exact_df) == 0 and len(near_df) == 0 and (loc_q or nb_q):
            near_mask_city = (~exact_mask) & m_near_p & m_near_beds & m_near_baths & m_near_area
            near_df = seg_df[near_mask_city].copy()

        near_cards = score_and_sort(near_df, is_exact=False) if len(exact_df) < 5 else []

        # Build filter relaxation hints so the user can relax individual constraints
        hints: list[SearchRelaxationHint] = []
        if req.min_price is not None or req.max_price is not None:
            cnt_no_budget = int((m_loc & m_beds & m_baths & m_area).sum())
            cnt_tol_budget = int((m_near_p & m_loc & m_beds & m_baths & m_area).sum())
            hints.append(
                SearchRelaxationHint(
                    filter_name="budget_tolerance",
                    label=f"Expand budget by ±{int(tol*100)}%",
                    resulting_count=cnt_tol_budget,
                )
            )
            hints.append(
                SearchRelaxationHint(
                    filter_name="clear_budget",
                    label="Remove budget bounds",
                    resulting_count=cnt_no_budget,
                )
            )
        if loc_q or nb_q:
            hints.append(
                SearchRelaxationHint(
                    filter_name="clear_location",
                    label=f"Search all {req.city} neighbourhoods",
                    resulting_count=int((m_budget & m_beds & m_baths & m_area).sum()),
                )
            )
        if req.beds is not None or req.baths is not None:
            hints.append(
                SearchRelaxationHint(
                    filter_name="clear_rooms",
                    label="Relax bedroom & bathroom minimums",
                    resulting_count=int((m_budget & m_loc & m_area).sum()),
                )
            )
        if min_marla is not None or max_marla is not None:
            hints.append(
                SearchRelaxationHint(
                    filter_name="clear_area",
                    label="Remove area filter",
                    resulting_count=int((m_budget & m_loc & m_beds & m_baths).sum()),
                )
            )

        showing_near = len(exact_cards) == 0 and len(near_cards) > 0
        if len(exact_cards) > 0:
            status = "ok"
            message = f"Found {len(exact_df)} exact matching {req.purpose.lower()} houses in {req.city}."
        elif len(near_cards) > 0:
            status = "near_matches_only"
            message = (
                f"No exact matches found for all selected filters. Showing {len(near_cards)} clearly labelled "
                f"near matches within ±{int(tol*100)}% tolerance."
            )
        else:
            status = "no_results"
            message = (
                f"No exact or near-matching houses found for {req.purpose} in {req.city}. "
                "Try relaxing your budget range, area, or location filter."
            )

        return {
            "status": status,
            "total_exact_matches": int(len(exact_df)),
            "total_near_matches": int(len(near_df)),
            "showing_near_matches": showing_near,
            "message": message,
            "historical_notice": HISTORICAL_NOTICE,
            "exact_matches": exact_cards,
            "near_matches": near_cards,
            "relaxation_hints": hints,
        }

    # ------------------------------------------------------------------
    # Feature B — Prediction + Explainable Comparable Properties
    # ------------------------------------------------------------------
    def recommend_comparable_properties(
        self,
        *,
        purpose: str,
        city: str,
        target_price_pkr: float | None = None,
        size_sqft: float | None = None,
        beds: int | None = None,
        baths: int | None = None,
        location: str | None = None,
        neighbourhood: str | None = None,
        exclude_listing_id: int | None = None,
        limit: int = 6,
    ) -> list[PropertyCard]:
        """Find actual comparable properties in the same city & purpose.

        Never ranks by price similarity alone: blends structural similarity
        (area 35%, location 30%, beds/baths 20%, price proximity 15%).
        """
        sub = self.df[(self.df["purpose"] == purpose) & (self.df["city"] == city)].copy()
        if exclude_listing_id is not None:
            sub = sub[sub["listing_id"] != exclude_listing_id]
        if len(sub) == 0:
            return []

        loc_q = location.strip().lower() if location else ""
        nb_q = neighbourhood.strip().lower() if neighbourhood else ""

        scored: list[tuple[float, PropertyCard]] = []
        for _, r in sub.iterrows():
            reasons: list[str] = []
            # 1. Area similarity (weight 0.35)
            if size_sqft and size_sqft > 0:
                rel_area = abs(float(r["size_sqft"]) - size_sqft) / max(size_sqft, 1.0)
                area_score = max(0.0, 1.0 - min(rel_area / 0.60, 1.0))
                if rel_area <= 0.15:
                    reasons.append(f"Similar size ({r['size']})")
            else:
                area_score = 0.5

            # 2. Location similarity (weight 0.30)
            loc_score = 0.15
            if loc_q and loc_q == r["location_low"]:
                loc_score = 1.0
                reasons.append(f"Same location ({r['location']})")
            elif nb_q and nb_q == r["neighbourhood_low"]:
                loc_score = 0.80
                reasons.append(f"Same neighbourhood ({r['neighbourhood']})")
            elif loc_q and (loc_q in r["location_low"] or r["sub_location_low"] in loc_q):
                loc_score = 0.70
                reasons.append(f"Nearby ({r['location']})")
            elif nb_q and nb_q in r["location_low"]:
                loc_score = 0.65
                reasons.append(f"Nearby ({r['neighbourhood']})")

            # 3. Beds & baths similarity (weight 0.20)
            bed_score = 0.5
            bath_score = 0.5
            if beds is not None and pd.notna(r["beds"]):
                diff_bed = abs(int(r["beds"]) - beds)
                bed_score = max(0.0, 1.0 - diff_bed / 3.0)
                if diff_bed == 0:
                    reasons.append(f"Same {beds} beds")
            if baths is not None and pd.notna(r["baths"]):
                diff_bath = abs(int(r["baths"]) - baths)
                bath_score = max(0.0, 1.0 - diff_bath / 3.0)
            room_score = 0.6 * bed_score + 0.4 * bath_score

            # 4. Price proximity to predicted/target price (weight 0.15)
            price_diff = None
            price_diff_pct = None
            if target_price_pkr and target_price_pkr > 0:
                price_diff = float(r["price_pkr"]) - float(target_price_pkr)
                price_diff_pct = (price_diff / float(target_price_pkr)) * 100.0
                rel_p = abs(price_diff) / float(target_price_pkr)
                price_score = max(0.0, 1.0 - min(rel_p / 0.70, 1.0))
                if abs(price_diff_pct) <= 15.0:
                    reasons.append(f"Asking price within {abs(price_diff_pct):.0f}% of estimate")
            else:
                price_score = 0.5

            # Require minimum structural relevance so price-only accidents don't dominate
            structural_sim = 0.35 * area_score + 0.30 * loc_score + 0.20 * room_score
            if size_sqft and area_score < 0.15 and loc_score < 0.5:
                continue

            total_score = structural_sim + 0.15 * price_score
            if not reasons:
                reasons.append(f"Same city & purpose ({city} {purpose})")

            scored.append(
                (
                    total_score,
                    _row_to_card(
                        r,
                        match_type="comparable",
                        relevance_score=total_score,
                        match_reasons=reasons,
                        price_diff_pkr=price_diff,
                        price_diff_pct=price_diff_pct,
                    ),
                )
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        return [card for _, card in scored[:limit]]

    def predict_and_recommend(self, req: PredictRequest) -> dict[str, Any]:
        pred = self.predictor.predict(
            purpose=req.purpose,
            city=req.city,
            area_value=req.area_value,
            area_unit=req.area_unit,
            location=req.location,
            neighbourhood=req.neighbourhood,
            sub_location=req.sub_location,
            beds=req.beds,
            baths=req.baths,
            property_type=req.property_type,
        )
        comparables = self.recommend_comparable_properties(
            purpose=pred["purpose"],
            city=pred["city"],
            target_price_pkr=pred["predicted_price_pkr"],
            size_sqft=pred["size_sqft"],
            beds=req.beds,
            baths=req.baths,
            location=pred["location"],
            neighbourhood=pred["neighbourhood"],
            limit=6,
        )
        pred["comparable_listings"] = comparables
        pred["disclaimer"] = PREDICTION_DISCLAIMER
        return pred

    def get_property_detail(self, listing_id: int) -> dict[str, Any] | None:
        if listing_id not in self._by_listing_id.index:
            return None
        row = self._by_listing_id.loc[listing_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        card = _row_to_card(row)
        similar = self.recommend_comparable_properties(
            purpose=str(row["purpose"]),
            city=str(row["city"]),
            target_price_pkr=float(row["price_pkr"]),
            size_sqft=float(row["size_sqft"]),
            beds=None if pd.isna(row["beds"]) else int(row["beds"]),
            baths=None if pd.isna(row["baths"]) else int(row["baths"]),
            location=str(row["location"]),
            neighbourhood=str(row["neighbourhood"]),
            exclude_listing_id=listing_id,
            limit=4,
        )
        return {
            "property": card,
            "similar_properties": similar,
            "historical_notice": HISTORICAL_NOTICE,
        }
