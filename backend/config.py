"""
Backend application configuration.
"""

from __future__ import annotations

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "property_dataset_lahore_karachi.csv"
FALLBACK_DATA_PATH = ROOT_DIR / "property_dataset_lahore_karachi.csv"
MODELS_DIR = ROOT_DIR / "models"
FRONTEND_DIR = ROOT_DIR / "frontend"

APP_TITLE = "PropertyAI — Intelligent Real Estate Search & Price Prediction API"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = (
    "FastAPI backend powering PropertyAI: budget-based house search & recommendation "
    "and ML-driven price estimation for Lahore and Karachi based on Zameen.com data."
)

CORS_ORIGINS = ["*"]
