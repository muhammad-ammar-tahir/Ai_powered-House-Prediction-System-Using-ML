import { apiRequest, escapeHTML, formatPKRExact, renderPropertyCard, wireMobileNav } from "./api.js";

wireMobileNav();

const form = document.getElementById("predict-form");
const purposeEl = document.getElementById("purpose");
const cityEl = document.getElementById("city");
const nbEl = document.getElementById("neighbourhood");
const locEl = document.getElementById("location");
const areaValEl = document.getElementById("area_value");
const areaUnitEl = document.getElementById("area_unit");
const bedsEl = document.getElementById("beds");
const bathsEl = document.getElementById("baths");

const errBox = document.getElementById("predict-error");
const btn = document.getElementById("predict-btn");
const btnText = document.getElementById("predict-btn-text");
const spinner = document.getElementById("predict-spinner");

const emptyState = document.getElementById("predict-empty");
const resultBox = document.getElementById("predict-result");

let locationCache = [];

async function loadCityLocations() {
  const city = cityEl.value;
  const data = await apiRequest(`/locations?city=${encodeURIComponent(city)}`);
  locationCache = data.locations || [];

  const nbs = data.neighbourhoods || [];
  nbEl.innerHTML = nbs
    .map((n) => `<option value="${escapeHTML(n.neighbourhood)}">${escapeHTML(n.neighbourhood)} (${n.count})</option>`)
    .join("");

  // Default to DHA Defence if present
  const dha = nbs.find((n) => n.neighbourhood === "DHA Defence");
  if (dha) nbEl.value = "DHA Defence";

  populateLocations(nbEl.value);
}

function populateLocations(selectedNb) {
  const filtered = selectedNb
    ? locationCache.filter((l) => l.neighbourhood.toLowerCase() === selectedNb.toLowerCase())
    : locationCache;
  locEl.innerHTML =
    `<option value="">Neighbourhood-Level Estimate (${escapeHTML(selectedNb || "All")})</option>` +
    filtered
      .slice(0, 200)
      .map((l) => `<option value="${escapeHTML(l.location)}">${escapeHTML(l.location)} (${l.count})</option>`)
      .join("");
}

cityEl.addEventListener("change", () => {
  loadCityLocations().catch((err) => showError(err.message));
});

nbEl.addEventListener("change", () => {
  populateLocations(nbEl.value);
});

function showError(msg) {
  errBox.textContent = msg;
  errBox.classList.remove("hidden");
}

function hideError() {
  errBox.classList.add("hidden");
  errBox.textContent = "";
}

function setLoading(isLoading) {
  btn.disabled = isLoading;
  btnText.textContent = isLoading ? "Running ML Pipeline..." : "Predict House Price";
  spinner.classList.toggle("hidden", !isLoading);
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  hideError();

  const area = Number(areaValEl.value);
  if (!Number.isFinite(area) || area <= 0) {
    showError("Please enter a valid positive property area.");
    return;
  }

  setLoading(true);
  try {
    const payload = {
      purpose: purposeEl.value,
      city: cityEl.value,
      neighbourhood: nbEl.value || null,
      location: locEl.value || null,
      beds: bedsEl.value ? Number(bedsEl.value) : null,
      baths: bathsEl.value ? Number(bathsEl.value) : null,
      area_value: area,
      area_unit: areaUnitEl.value,
      property_type: "House",
    };

    const res = await apiRequest("/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    });

    emptyState.classList.add("hidden");
    resultBox.classList.remove("hidden");

    document.getElementById("res-status-badge").textContent = `Status: ${res.prediction_status.toUpperCase()}`;
    document.getElementById("res-formatted-price").textContent =
      res.purpose === "Rent" ? `${res.formatted_price} / month` : res.formatted_price;
    document.getElementById("res-exact-pkr").textContent = `(${formatPKRExact(res.predicted_price_pkr)})`;
    document.getElementById("res-range").textContent = `${res.uncertainty.formatted_typical_range} (±${res.uncertainty.median_rel_error_pct}%)`;
    document.getElementById("res-model").textContent = res.model_used;
    document.getElementById("res-disclaimer").textContent = res.disclaimer;

    document.getElementById("res-limitations").innerHTML = (res.limitations || [])
      .map((l) => `<li>${escapeHTML(l)}</li>`)
      .join("");

    const compsGrid = document.getElementById("comparables-grid");
    if (res.comparable_listings && res.comparable_listings.length > 0) {
      compsGrid.innerHTML = res.comparable_listings
        .map((c) => renderPropertyCard(c, { showPriceDiff: true }))
        .join("");
    } else {
      compsGrid.innerHTML = `<div class="col-span-full p-5 bg-white border border-slate-200 rounded-xl text-sm text-slate-600">No closely comparable listings found in this city and size range.</div>`;
    }
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(false);
  }
});

loadCityLocations().catch((err) => showError(`Failed to load locations: ${err.message}`));
