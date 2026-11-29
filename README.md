# PropertyAI — AI-Powered Real Estate Price Prediction & Intelligent Property Recommendation Platform

**PropertyAI** is an end-to-end AI Engineering platform built on `5,643` residential property listings from Zameen.com across **Lahore** and **Karachi** (`Buy` and `Rent`). It combines a reproducible Scikit-learn/XGBoost ML pipeline with a modular FastAPI backend and a responsive Tailwind CSS frontend.

---

## Key Features

1. **Feature A — Find Properties Within Budget (`POST /search`):**
   - Searches actual verified dataset records (never invents listings).
   - Separates **Exact Matches** from clearly labelled **Near Matches** (±20% configurable tolerance).
   - Explainable preference relevance ranking with human-readable match reasons and one-click filter relaxation hints.
2. **Feature B — AI Property Price Prediction (`POST /predict`):**
   - Routes Buy and Rent requests to separate, end-to-end serialized `ExtraTreesRegressor` pipelines with `log1p(price_pkr)` target transformation and hierarchical unseen-location fallback.
   - Returns predicted price in PKR and Lakh/Crore formatting, empirical segment error bands (`P50`), transparent limitations, and structurally comparable real listings.
3. **Property Snapshot Explorer (`GET /properties/{listing_id}` & `GET /recommendations`):**
   - Full listing details with original Zameen.com snapshot links and structurally similar houses.

---

## Technology Stack

- **Data & ML:** Python 3.14, Pandas, NumPy, Scikit-learn (`Pipeline`, `ColumnTransformer`, `TransformedTargetRegressor`, `ExtraTreesRegressor`, `GradientBoostingRegressor`, `HistGradientBoostingRegressor`), XGBoost, Joblib
- **Visualization & EDA:** Matplotlib, Seaborn (`reports/figures/` — 15 charts)
- **Backend:** FastAPI, Uvicorn, Pydantic v2
- **Frontend:** HTML5, CSS3, Tailwind CSS, Vanilla ES Modules
- **Testing:** Pytest, FastAPI `TestClient` (httpx)

---

## Dataset Summary

- **File:** `data/property_dataset_lahore_karachi.csv` (`5,643` rows × `20` columns)
- **Segments:** Lahore Buy (`2,061`), Lahore Rent (`1,006`), Karachi Buy (`1,538`), Karachi Rent (`1,038`)
- **Property Type:** `House` (`5,602` records = `99.27%`; `41` unspecified records)
- **Area Standard:** `1 Marla = 272.25 Sq. Ft.` | `1 Kanal = 20 Marla (5,445 Sq. Ft.)` | `1 Sq. Yd. = 9 Sq. Ft.`

---

## Project Structure

```text
zammenai/
├── data/
│   └── property_dataset_lahore_karachi.csv
├── src/
│   ├── data_audit.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── evaluate.py
│   ├── train.py
│   └── inference.py
├── models/
│   ├── buy_model.joblib
│   ├── rent_model.joblib
│   └── model_metadata.json
├── backend/
│   ├── config.py
│   ├── schemas.py
│   ├── services.py
│   └── main.py
├── frontend/
│   ├── index.html
│   ├── search.html
│   ├── predict.html
│   ├── property.html
│   ├── css/styles.css
│   └── js/{api,home,search,predict,property}.js
├── docs/
│   ├── PROJECT_LOG.md
│   ├── EXPERIMENTS.md
│   ├── MODEL_CARD.md
│   └── ARCHITECTURE.html
├── reports/
│   ├── figures/ (15 EDA charts)
│   ├── data_quality_report.md
│   ├── eda_summary.md
│   └── experiment_results.json
├── tests/
├── requirements.txt
└── README.md
```

---

## Setup & Execution Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Reproduce Data Audit, EDA & Model Training (Optional — pre-trained artifacts included in `models/`)
```bash
python src/data_audit.py
python src/eda.py
python src/train.py
```

### 3. Run the FastAPI Backend & Frontend
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Then open:
- **Website:** http://127.0.0.1:8000/index.html
- **Swagger API Docs:** http://127.0.0.1:8000/docs
- **Architecture Diagram:** Open [docs/ARCHITECTURE.html](docs/ARCHITECTURE.html) directly in any browser.

### 4. Run Automated Tests
```bash
pytest -v
```

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | API & model availability status |
| `GET` | `/metadata` | Supported cities, purposes, filters, dataset summary & model metrics |
| `GET` | `/locations` | Dynamic neighbourhoods & locations (filterable by `city`, `neighbourhood`, `q`) |
| `GET` | `/listings/showcase` | Featured and recent snapshot listings for homepage |
| `POST` | `/search` | Budget-based house search with exact/near match ranking & relaxation hints |
| `POST` | `/predict` | ML price estimation (PKR + Lakh/Crore) + empirical error band + comparables |
| `GET` | `/properties/{listing_id}` | Individual listing snapshot details + similar properties |
| `GET` | `/recommendations` | Comparable actual houses matched by area, location, rooms & price |

---

## Model Performance Summary (Untouched Test Set, `n = 1,122`)

- **Selected Architecture:** Architecture A — Separate `Buy` and `Rent` `ExtraTreesRegressor` pipelines (`log1p` target), chosen strictly via 5-fold GroupKFold training CV MAE.
- **Buy Model (`n=719`):** `MAE = 17,697,983 PKR` | `RMSE = 44,665,765 PKR` | `R² = 0.8806` | `MedAE = 5,860,431 PKR`
- **Rent Model (`n=403`):** `MAE = 105,331 PKR` | `RMSE = 198,737 PKR` | `R² = 0.7835` | `MedAE = 49,355 PKR`
- **Segment R²:** Lahore Buy `0.7989`, Karachi Buy `0.8884`, Lahore Rent `0.6481`, Karachi Rent `0.7999`.

See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) and [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for full benchmarks, location-grouped generalization tests, and error analysis.

---

## Limitations

- Listings reflect **historical asking prices** scraped from Zameen.com (`2026-11-21` to `2026-11-27`), not live availability or closed sale prices.
- Strictly scoped to **Houses** in **Lahore and Karachi**; apartments, plots, and commercial properties are not supported.
- Predictions are statistical approximations (not formal bank or legal appraisals) and carry higher variance on ultra-luxury estates (`>1 Kanal`) and unseen neighbourhoods.
