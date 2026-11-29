"""
Automated FastAPI Endpoint & Service Tests for PropertyAI.

"""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from backend.main import app, get_service


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_metadata_endpoints(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["total_listings"] == 5643
    assert body["models_loaded"] == {"Buy": True, "Rent": True}

    m = client.get("/metadata")
    assert m.status_code == 200
    meta = m.json()
    assert meta["supported_cities"] == ["Lahore", "Karachi"]
    assert meta["supported_purposes"] == ["Buy", "Rent"]
    assert meta["supported_property_types"] == ["House"]


def test_locations_endpoint_filtering(client: TestClient) -> None:
    r = client.get("/locations?city=Karachi")
    assert r.status_code == 200
    data = r.json()
    assert data["city_filter"] == "Karachi"
    assert data["total_neighbourhoods"] > 50
    assert all(item["city"] == "Karachi" for item in data["locations"])


def test_predict_endpoint_buy_and_rent(client: TestClient) -> None:
    r_buy = client.post(
        "/predict",
        json={
            "purpose": "Buy",
            "city": "Lahore",
            "neighbourhood": "DHA Defence",
            "location": "DHA Phase 6, DHA Defence",
            "beds": 5,
            "baths": 6,
            "area_value": 20,
            "area_unit": "Marla",
        },
    )
    assert r_buy.status_code == 200
    p_buy = r_buy.json()
    assert p_buy["prediction_status"] == "success"
    assert p_buy["predicted_price_pkr"] > 10_000_000
    assert len(p_buy["comparable_listings"]) > 0
    assert len(p_buy["limitations"]) > 0

    r_rent = client.post(
        "/predict",
        json={
            "purpose": "Rent",
            "city": "Karachi",
            "neighbourhood": "Clifton",
            "beds": 4,
            "baths": 4,
            "area_value": 500,
            "area_unit": "Sq. Yd.",
        },
    )
    assert r_rent.status_code == 200
    assert r_rent.json()["predicted_price_pkr"] > 50_000


def test_predict_invalid_input_returns_422(client: TestClient) -> None:
    r = client.post(
        "/predict",
        json={
            "purpose": "Buy",
            "city": "Islamabad",
            "area_value": 10,
            "area_unit": "Marla",
        },
    )
    assert r.status_code == 422


def test_search_exact_near_and_no_results(client: TestClient) -> None:
    r_exact = client.post(
        "/search",
        json={
            "purpose": "Buy",
            "city": "Lahore",
            "min_price": 25_000_000,
            "max_price": 60_000_000,
            "beds": 4,
            "limit": 10,
        },
    )
    assert r_exact.status_code == 200
    d_exact = r_exact.json()
    assert d_exact["total_exact_matches"] > 0
    assert all(c["city"] == "Lahore" and c["purpose"] == "Buy" for c in d_exact["exact_matches"])

    # Impossible budget -> no results + helpful relaxation hints
    r_none = client.post(
        "/search",
        json={
            "purpose": "Buy",
            "city": "Karachi",
            "min_price": 100,
            "max_price": 500,
        },
    )
    assert r_none.status_code == 200
    d_none = r_none.json()
    assert d_none["status"] == "no_results"
    assert d_none["total_exact_matches"] == 0
    assert len(d_none["relaxation_hints"]) > 0


def test_property_detail_and_recommendations(client: TestClient) -> None:
    s = client.post("/search", json={"purpose": "Buy", "city": "Lahore", "limit": 1}).json()
    lid = s["exact_matches"][0]["listing_id"]

    r_det = client.get(f"/properties/{lid}")
    assert r_det.status_code == 200
    assert r_det.json()["property"]["listing_id"] == lid

    r_404 = client.get("/properties/999999999")
    assert r_404.status_code == 404

    r_rec = client.get(
        "/recommendations?purpose=Buy&city=Lahore&predicted_price_pkr=45000000&area_value=10&area_unit=Marla&limit=4"
    )
    assert r_rec.status_code == 200
    assert r_rec.json()["total_found"] == 4


def test_model_unavailable_returns_503(client: TestClient, monkeypatch) -> None:
    svc = get_service()
    orig_models = dict(svc.predictor.models)
    try:
        svc.predictor.models.pop("Buy", None)
        r = client.post(
            "/predict",
            json={"purpose": "Buy", "city": "Lahore", "area_value": 10, "area_unit": "Marla"},
        )
        assert r.status_code == 503
    finally:
        svc.predictor.models = orig_models
