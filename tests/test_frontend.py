"""
Automated Frontend Asset, Serving & Structure Tests for PropertyAI.
"""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from backend.main import app


FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def test_frontend_pages_served_by_fastapi() -> None:
    with TestClient(app) as client:
        for page in ("/index.html", "/search.html", "/predict.html", "/property.html"):
            r = client.get(page)
            assert r.status_code == 200
            assert "PropertyAI" in r.text


def test_frontend_responsive_and_journey_elements() -> None:
    index_html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    search_html = (FRONTEND_DIR / "search.html").read_text(encoding="utf-8")
    predict_html = (FRONTEND_DIR / "predict.html").read_text(encoding="utf-8")
    property_html = (FRONTEND_DIR / "property.html").read_text(encoding="utf-8")

    # Mobile responsive menu & viewport meta
    for html in (index_html, search_html, predict_html, property_html):
        assert 'name="viewport"' in html
        assert "mobile-menu-btn" in html

    # Feature A search controls & relaxation container
    for token in ("search-form", "neighbourhood", "min_price", "max_price", "relaxation-bar"):
        assert token in search_html

    # Feature B prediction controls, loading spinner, error & limitations
    for token in ("predict-form", "predict-spinner", "predict-error", "res-limitations", "comparables-grid"):
        assert token in predict_html

    # JS API wiring
    api_js = (FRONTEND_DIR / "js" / "api.js").read_text(encoding="utf-8")
    search_js = (FRONTEND_DIR / "js" / "search.js").read_text(encoding="utf-8")
    predict_js = (FRONTEND_DIR / "js" / "predict.js").read_text(encoding="utf-8")
    assert "/locations" in search_js and "/search" in search_js
    assert "/locations" in predict_js and "/predict" in predict_js
    assert "formatPKRShort" in api_js
