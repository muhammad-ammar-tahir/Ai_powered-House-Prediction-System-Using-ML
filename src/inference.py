"""Stage 6 Inference Engine for PropertyAI.

Loads serialized joblib pipelines (`buy_model.joblib`, `rent_model.joblib`)
and `model_metadata.json`, validates inputs, executes predictions, formats
PKR values in Lakh/Crore, and computes empirical segment uncertainty bands.

"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.preprocessing import (
    CORE_INPUT_COLUMNS,
    SQFT_PER_KANAL,
    SQFT_PER_MARLA,
    SQFT_PER_SQYD,
    VALID_CITIES,
    VALID_PURPOSES,
    format_pkr_lakh_crore,
    normalize_neighbourhood_token,
    normalize_text,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = ROOT_DIR / "models"


class ModelUnavailableError(RuntimeError):
    """Raised when a requested trained model artifact is not loaded or missing."""


def convert_area_to_sqft(area_value: float, area_unit: str = "Marla") -> float:
    """Convert supported area units (Marla, Kanal, Sq. Ft., Sq. Yd.) to canonical Sq. Ft."""
    if area_value <= 0:
        raise ValueError("Area must be strictly positive.")
    u = area_unit.strip().lower()
    if u in ("marla", "marlas"):
        return float(area_value) * SQFT_PER_MARLA
    if u in ("kanal", "kanals"):
        return float(area_value) * SQFT_PER_KANAL
    if u in ("sq. ft.", "sqft", "sq ft", "square feet"):
        return float(area_value)
    if u in ("sq. yd.", "sqyd", "sq yd", "square yards", "square yard"):
        return float(area_value) * SQFT_PER_SQYD
    raise ValueError(f"Unsupported area_unit: {area_unit}")


class PropertyPricePredictor:
    """Loads Buy & Rent sklearn pipelines and serves validated predictions."""

    def __init__(self, models_dir: str | Path | None = None) -> None:
        self.models_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        self.models: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.load_errors: dict[str, str] = {}
        self.reload()

    def reload(self) -> None:
        self.models = {}
        self.load_errors = {}
        meta_path = self.models_dir / "model_metadata.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {}

        for purpose, fname in (("Buy", "buy_model.joblib"), ("Rent", "rent_model.joblib")):
            artifact = self.models_dir / fname
            if artifact.exists():
                try:
                    self.models[purpose] = joblib.load(artifact)
                except Exception as exc:
                    self.load_errors[purpose] = f"Failed to load {artifact.name}: {exc}"
            else:
                self.load_errors[purpose] = f"Model artifact not found: {artifact}"

    def is_model_available(self, purpose: str) -> bool:
        return purpose in self.models

    def availability_status(self) -> dict[str, bool]:
        return {purpose: (purpose in self.models) for purpose in VALID_PURPOSES}

    def predict(
        self,
        *,
        purpose: str,
        city: str,
        area_value: float,
        area_unit: str = "Marla",
        location: str | None = None,
        neighbourhood: str | None = None,
        sub_location: str | None = None,
        beds: int | float | None = None,
        baths: int | float | None = None,
        property_type: str = "House",
    ) -> dict[str, Any]:
        purpose_norm = normalize_text(purpose)
        city_norm = normalize_text(city)
        if purpose_norm not in VALID_PURPOSES:
            raise ValueError(f"Unsupported purpose '{purpose}'. Must be one of {VALID_PURPOSES}.")
        if city_norm not in VALID_CITIES:
            raise ValueError(f"Unsupported city '{city}'. Must be one of {VALID_CITIES}.")
        if not self.is_model_available(purpose_norm):
            reason = self.load_errors.get(purpose_norm, "Model not loaded.")
            raise ModelUnavailableError(f"Prediction model for '{purpose_norm}' is unavailable: {reason}")

        size_sqft = convert_area_to_sqft(area_value, area_unit)
        size_marla = size_sqft / SQFT_PER_MARLA

        nb_norm = normalize_neighbourhood_token(neighbourhood)
        sub_norm = normalize_text(sub_location)
        loc_norm = normalize_text(location)

        if not loc_norm:
            if sub_norm and nb_norm:
                loc_norm = f"{sub_norm}, {nb_norm}"
            elif nb_norm:
                loc_norm = f"{nb_norm}, {city_norm}"
            else:
                loc_norm = city_norm
        if not sub_norm:
            sub_norm = loc_norm.split(",")[0].strip()
        if not nb_norm:
            parts = [p.strip() for p in loc_norm.split(",") if p.strip()]
            nb_norm = parts[1] if len(parts) >= 2 else sub_norm

        pt_norm = normalize_text(property_type) or "House"

        row = pd.DataFrame(
            [
                {
                    "city": city_norm,
                    "purpose": purpose_norm,
                    "location": loc_norm,
                    "neighbourhood": nb_norm,
                    "sub_location": sub_norm,
                    "beds": float(beds) if beds is not None else float("nan"),
                    "baths": float(baths) if baths is not None else float("nan"),
                    "size_sqft": float(size_sqft),
                    "property_type": pt_norm,
                }
            ]
        )[list(CORE_INPUT_COLUMNS)]

        model = self.models[purpose_norm]
        raw_pred = float(model.predict(row)[0])
        predicted_pkr = max(1000.0, round(raw_pred, 0))

        segment = f"{city_norm} {purpose_norm}"
        bands = self.metadata.get("uncertainty_bands_by_segment", {}).get(segment, {})
        med_rel = float(bands.get("median_rel_error", 0.15))
        p75_rel = float(bands.get("p75_rel_error", 0.28))

        low_pkr = max(1000.0, round(predicted_pkr * (1.0 - med_rel), 0))
        high_pkr = round(predicted_pkr * (1.0 + med_rel), 0)

        model_info = self.metadata.get("models", {}).get(purpose_norm, {})
        algo_name = model_info.get("algorithm", "ExtraTrees")

        return {
            "prediction_status": "success",
            "city": city_norm,
            "purpose": purpose_norm,
            "location": loc_norm,
            "neighbourhood": nb_norm,
            "sub_location": sub_norm,
            "property_type": pt_norm,
            "size_sqft": round(size_sqft, 2),
            "size_marla": round(size_marla, 2),
            "predicted_price_pkr": predicted_pkr,
            "formatted_price": format_pkr_lakh_crore(predicted_pkr),
            "model_used": f"{algo_name} ({purpose_norm} Pipeline, log1p target)",
            "uncertainty": {
                "basis": f"Empirical held-out test residual distribution for {segment}",
                "median_rel_error_pct": round(med_rel * 100.0, 1),
                "p75_rel_error_pct": round(p75_rel * 100.0, 1),
                "typical_range_low_pkr": low_pkr,
                "typical_range_high_pkr": high_pkr,
                "formatted_typical_range": f"{format_pkr_lakh_crore(low_pkr)} – {format_pkr_lakh_crore(high_pkr)}",
            },
            "limitations": self.metadata.get(
                "limitations",
                [
                    "Estimate is derived from historical Zameen.com asking prices (Nov 2026), not a guaranteed market valuation."
                ],
            ),
        }
