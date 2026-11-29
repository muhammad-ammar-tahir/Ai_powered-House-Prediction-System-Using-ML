"""
FastAPI entrypoint for PropertyAI.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import (
    APP_DESCRIPTION,
    APP_TITLE,
    APP_VERSION,
    CORS_ORIGINS,
    FRONTEND_DIR,
)
from backend.schemas import (
    AreaUnitLiteral,
    CityLiteral,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    PropertyDetailResponse,
    PurposeLiteral,
    RecommendationsResponse,
    SearchRequest,
    SearchResponse,
)
from backend.services import HISTORICAL_NOTICE, PropertyAIService
from src.inference import ModelUnavailableError, convert_area_to_sqft


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("propertyai.api")

_service: PropertyAIService | None = None


def get_service() -> PropertyAIService:
    global _service
    if _service is None:
        _service = PropertyAIService()
    return _service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Initializing PropertyAIService on application startup...")
    get_service()
    yield
    logger.info("Shutting down PropertyAIService.")


app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description=APP_DESCRIPTION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> dict[str, Any]:
    svc = get_service()
    return svc.get_health()


@app.get("/metadata", tags=["Metadata"])
def metadata() -> dict[str, Any]:
    svc = get_service()
    return svc.get_metadata()


@app.get("/locations", tags=["Metadata"])
def locations(
    city: CityLiteral | None = Query(default=None),
    neighbourhood: str | None = Query(default=None),
    q: str | None = Query(default=None, description="Substring search across location/neighbourhood"),
) -> dict[str, Any]:
    svc = get_service()
    return svc.get_locations(city=city, neighbourhood=neighbourhood, query=q)


@app.get("/listings/showcase", tags=["Properties"])
def showcase_listings(limit: int = Query(default=8, ge=1, le=24)) -> dict[str, Any]:
    svc = get_service()
    return svc.get_featured_and_latest(limit=limit)


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_price(request: PredictRequest) -> dict[str, Any]:
    svc = get_service()
    try:
        return svc.predict_and_recommend(request)
    except ModelUnavailableError as exc:
        logger.error("Model unavailable during /predict: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/search", response_model=SearchResponse, tags=["Search"])
def search_properties(request: SearchRequest) -> dict[str, Any]:
    svc = get_service()
    try:
        return svc.search_properties(request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/properties/{listing_id}", response_model=PropertyDetailResponse, tags=["Properties"])
def property_detail(listing_id: int) -> dict[str, Any]:
    svc = get_service()
    detail = svc.get_property_detail(listing_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Listing ID {listing_id} not found.")
    return detail


@app.get("/recommendations", response_model=RecommendationsResponse, tags=["Recommendations"])
def recommendations(
    purpose: PurposeLiteral = Query(...),
    city: CityLiteral = Query(...),
    predicted_price_pkr: float | None = Query(default=None, gt=0),
    area_value: float | None = Query(default=None, gt=0),
    area_unit: AreaUnitLiteral = Query(default="Marla"),
    beds: int | None = Query(default=None, ge=1, le=15),
    baths: int | None = Query(default=None, ge=1, le=15),
    location: str | None = Query(default=None),
    neighbourhood: str | None = Query(default=None),
    limit: int = Query(default=6, ge=1, le=30),
) -> dict[str, Any]:
    svc = get_service()
    size_sqft = convert_area_to_sqft(area_value, area_unit) if area_value is not None else None
    recs = svc.recommend_comparable_properties(
        purpose=purpose,
        city=city,
        target_price_pkr=predicted_price_pkr,
        size_sqft=size_sqft,
        beds=beds,
        baths=baths,
        location=location,
        neighbourhood=neighbourhood,
        limit=limit,
    )
    return {
        "city": city,
        "purpose": purpose,
        "reference_price_pkr": predicted_price_pkr,
        "total_found": len(recs),
        "recommendations": recs,
        "historical_notice": HISTORICAL_NOTICE,
    }


# Serve static frontend if present (API routes defined above take precedence)
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
