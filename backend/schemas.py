"""
Pydantic request and response schemas for PropertyAI API.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


CityLiteral = Literal["Lahore", "Karachi"]
PurposeLiteral = Literal["Buy", "Rent"]
AreaUnitLiteral = Literal["Marla", "Sq. Ft.", "Kanal", "Sq. Yd."]
SortByLiteral = Literal["relevance", "price_asc", "price_desc", "area_desc"]


class HealthResponse(BaseModel):
    status: str
    dataset_loaded: bool
    total_listings: int
    models_loaded: dict[str, bool]
    model_errors: dict[str, str] = Field(default_factory=dict)


class PredictRequest(BaseModel):
    purpose: PurposeLiteral
    city: CityLiteral
    location: str | None = Field(default=None, max_length=200)
    neighbourhood: str | None = Field(default=None, max_length=150)
    sub_location: str | None = Field(default=None, max_length=150)
    beds: int | None = Field(default=None, ge=1, le=15)
    baths: int | None = Field(default=None, ge=1, le=15)
    area_value: float = Field(..., gt=0, le=100000)
    area_unit: AreaUnitLiteral = "Marla"
    property_type: Literal["House"] = "House"

    @model_validator(mode="after")
    def validate_area_bounds(self) -> "PredictRequest":
        unit = self.area_unit
        if unit == "Marla" and not (1.0 <= self.area_value <= 500.0):
            raise ValueError("Area in Marla must be between 1 and 500.")
        if unit == "Kanal" and not (0.05 <= self.area_value <= 25.0):
            raise ValueError("Area in Kanal must be between 0.05 and 25.")
        if unit == "Sq. Yd." and not (30.0 <= self.area_value <= 15000.0):
            raise ValueError("Area in Sq. Yd. must be between 30 and 15,000.")
        if unit == "Sq. Ft." and not (250.0 <= self.area_value <= 120000.0):
            raise ValueError("Area in Sq. Ft. must be between 250 and 120,000.")
        return self


class UncertaintyInfo(BaseModel):
    basis: str
    median_rel_error_pct: float
    p75_rel_error_pct: float
    typical_range_low_pkr: float
    typical_range_high_pkr: float
    formatted_typical_range: str


class PropertyCard(BaseModel):
    listing_id: int
    title: str
    city: str
    purpose: str
    property_type: str
    price: str
    price_pkr: int
    location: str
    neighbourhood: str
    sub_location: str
    beds: int | None
    baths: int | None
    size: str
    size_marla: float
    size_sqft: float
    added: str
    scraped_at: str
    source_url: str
    source_site: str
    match_type: str | None = None
    relevance_score: float | None = None
    match_reasons: list[str] = Field(default_factory=list)
    price_diff_pkr: float | None = None
    price_diff_pct: float | None = None


class PredictResponse(BaseModel):
    prediction_status: str
    city: str
    purpose: str
    location: str
    neighbourhood: str
    sub_location: str
    property_type: str
    size_sqft: float
    size_marla: float
    predicted_price_pkr: float
    formatted_price: str
    model_used: str
    uncertainty: UncertaintyInfo
    comparable_listings: list[PropertyCard] = Field(default_factory=list)
    limitations: list[str]
    disclaimer: str


class SearchRequest(BaseModel):
    purpose: PurposeLiteral
    city: CityLiteral
    min_price: float | None = Field(default=None, ge=0)
    max_price: float | None = Field(default=None, gt=0)
    location: str | None = Field(default=None, max_length=200)
    neighbourhood: str | None = Field(default=None, max_length=150)
    beds: int | None = Field(default=None, ge=1, le=15)
    baths: int | None = Field(default=None, ge=1, le=15)
    area_value: float | None = Field(default=None, gt=0, le=100000)
    area_unit: AreaUnitLiteral = "Marla"
    min_area_marla: float | None = Field(default=None, gt=0, le=500)
    max_area_marla: float | None = Field(default=None, gt=0, le=500)
    property_type: Literal["House"] = "House"
    sort_by: SortByLiteral = "relevance"
    near_match_tolerance: float = Field(default=0.20, ge=0.05, le=0.50)
    limit: int = Field(default=24, ge=1, le=100)

    @model_validator(mode="after")
    def validate_ranges(self) -> "SearchRequest":
        if self.min_price is not None and self.max_price is not None and self.min_price > self.max_price:
            raise ValueError("min_price cannot exceed max_price.")
        if (
            self.min_area_marla is not None
            and self.max_area_marla is not None
            and self.min_area_marla > self.max_area_marla
        ):
            raise ValueError("min_area_marla cannot exceed max_area_marla.")
        return self


class SearchRelaxationHint(BaseModel):
    filter_name: str
    label: str
    resulting_count: int


class SearchResponse(BaseModel):
    status: str
    total_exact_matches: int
    total_near_matches: int
    showing_near_matches: bool
    message: str
    historical_notice: str
    exact_matches: list[PropertyCard]
    near_matches: list[PropertyCard]
    relaxation_hints: list[SearchRelaxationHint] = Field(default_factory=list)


class PropertyDetailResponse(BaseModel):
    property: PropertyCard
    similar_properties: list[PropertyCard] = Field(default_factory=list)
    historical_notice: str


class RecommendationsResponse(BaseModel):
    city: str
    purpose: str
    reference_price_pkr: float | None = None
    total_found: int
    recommendations: list[PropertyCard]
    historical_notice: str
