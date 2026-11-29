import { apiRequest, escapeHTML, formatPKRShort, renderPropertyCard, wireMobileNav } from "./api.js";

wireMobileNav();

const form = document.getElementById("search-form");
const purposeEl = document.getElementById("purpose");
const cityEl = document.getElementById("city");
const nbEl = document.getElementById("neighbourhood");
const locEl = document.getElementById("location");
const minPriceEl = document.getElementById("min_price");
const maxPriceEl = document.getElementById("max_price");
const bedsEl = document.getElementById("beds");
const bathsEl = document.getElementById("baths");
const areaValEl = document.getElementById("area_value");
const areaUnitEl = document.getElementById("area_unit");
const sortEl = document.getElementById("sort_by");

const statusBanner = document.getElementById("search-status-banner");
const relaxationBar = document.getElementById("relaxation-bar");
const relaxationBtns = document.getElementById("relaxation-buttons");
const resultsContainer = document.getElementById("results-container");

let locationCache = [];
let currentTolerance = 0.20;

function updatePriceHint(inputEl, hintId) {
  const hint = document.getElementById(hintId);
  const v = Number(inputEl.value);
  hint.textContent = inputEl.value && v > 0 ? formatPKRShort(v) : "";
}

minPriceEl.addEventListener("input", () => updatePriceHint(minPriceEl, "min_price_hint"));
maxPriceEl.addEventListener("input", () => updatePriceHint(maxPriceEl, "max_price_hint"));

async function loadMetadataAndLocations() {
  const meta = await apiRequest("/metadata");
  const bedsOpts = meta?.available_filters?.beds_options || [1, 2, 3, 4, 5, 6, 7];
  const bathsOpts = meta?.available_filters?.baths_options || [1, 2, 3, 4, 5, 6, 7];

  bedsEl.innerHTML = `<option value="">Any</option>` + bedsOpts.map((b) => `<option value="${b}">${b}+ Beds</option>`).join("");
  bathsEl.innerHTML = `<option value="">Any</option>` + bathsOpts.map((b) => `<option value="${b}">${b}+ Baths</option>`).join("");

  // Apply URL query parameters if navigated from homepage
  const params = new URLSearchParams(window.location.search);
  if (params.get("purpose")) purposeEl.value = params.get("purpose");
  if (params.get("city")) cityEl.value = params.get("city");
  if (params.get("max_price")) {
    maxPriceEl.value = params.get("max_price");
    updatePriceHint(maxPriceEl, "max_price_hint");
  }
  if (params.get("min_price")) {
    minPriceEl.value = params.get("min_price");
    updatePriceHint(minPriceEl, "min_price_hint");
  }
  if (params.get("beds")) bedsEl.value = params.get("beds");

  await refreshCityLocations();
  await executeSearch();
}

async function refreshCityLocations() {
  const city = cityEl.value;
  const data = await apiRequest(`/locations?city=${encodeURIComponent(city)}`);
  locationCache = data.locations || [];

  nbEl.innerHTML =
    `<option value="">All Neighbourhoods (${data.total_neighbourhoods})</option>` +
    (data.neighbourhoods || [])
      .map((n) => `<option value="${escapeHTML(n.neighbourhood)}">${escapeHTML(n.neighbourhood)} (${n.count})</option>`)
      .join("");

  populateLocationsDropdown("");
}

function populateLocationsDropdown(selectedNb) {
  const filtered = selectedNb
    ? locationCache.filter((l) => l.neighbourhood.toLowerCase() === selectedNb.toLowerCase())
    : locationCache;
  locEl.innerHTML =
    `<option value="">All Locations (${filtered.length})</option>` +
    filtered
      .slice(0, 250)
      .map((l) => `<option value="${escapeHTML(l.location)}">${escapeHTML(l.location)} (${l.count})</option>`)
      .join("");
}

cityEl.addEventListener("change", async () => {
  await refreshCityLocations();
});

nbEl.addEventListener("change", () => {
  populateLocationsDropdown(nbEl.value);
});

async function executeSearch() {
  const minP = minPriceEl.value ? Number(minPriceEl.value) : null;
  const maxP = maxPriceEl.value ? Number(maxPriceEl.value) : null;
  if (minP !== null && maxP !== null && minP > maxP) {
    statusBanner.className = "rounded-xl border border-rose-200 bg-rose-50 text-rose-800 p-4 text-sm";
    statusBanner.textContent = "Minimum budget cannot exceed maximum budget.";
    statusBanner.classList.remove("hidden");
    return;
  }

  resultsContainer.innerHTML = `
    <div class="grid grid-cols-1 sm:grid-cols-2 gap-5">
      <div class="h-80 rounded-xl skeleton-shimmer"></div>
      <div class="h-80 rounded-xl skeleton-shimmer"></div>
    </div>
  `;

  const payload = {
    purpose: purposeEl.value,
    city: cityEl.value,
    min_price: minP,
    max_price: maxP,
    neighbourhood: nbEl.value || null,
    location: locEl.value || null,
    beds: bedsEl.value ? Number(bedsEl.value) : null,
    baths: bathsEl.value ? Number(bathsEl.value) : null,
    area_value: areaValEl.value ? Number(areaValEl.value) : null,
    area_unit: areaUnitEl.value,
    sort_by: sortEl.value,
    near_match_tolerance: currentTolerance,
    limit: 24,
  };

  try {
    const res = await apiRequest("/search", {
      method: "POST",
      body: JSON.stringify(payload),
    });

    statusBanner.classList.remove("hidden");
    if (res.status === "ok") {
      statusBanner.className = "rounded-xl border border-emerald-200 bg-emerald-50 text-emerald-900 p-4 text-sm";
    } else if (res.status === "near_matches_only") {
      statusBanner.className = "rounded-xl border border-amber-200 bg-amber-50 text-amber-900 p-4 text-sm";
    } else {
      statusBanner.className = "rounded-xl border border-slate-200 bg-slate-100 text-slate-800 p-4 text-sm";
    }
    statusBanner.innerHTML = `
      <div class="font-semibold">${escapeHTML(res.message)}</div>
      <div class="mt-1 text-xs opacity-80">${escapeHTML(res.historical_notice)}</div>
    `;

    // Relaxation buttons
    if (res.relaxation_hints && res.relaxation_hints.length > 0) {
      relaxationBar.classList.remove("hidden");
      relaxationBtns.innerHTML = res.relaxation_hints
        .map(
          (h) => `
          <button type="button" data-relax="${escapeHTML(h.filter_name)}" class="relax-btn px-3 py-1.5 rounded-lg border border-slate-300 hover:border-teal-500 hover:bg-teal-50 text-xs font-medium text-slate-700 transition-colors">
            ${escapeHTML(h.label)} <span class="text-slate-400">(${h.resulting_count})</span>
          </button>
        `
        )
        .join("");
      document.querySelectorAll(".relax-btn").forEach((btn) => {
        btn.addEventListener("click", () => applyRelaxation(btn.getAttribute("data-relax")));
      });
    } else {
      relaxationBar.classList.add("hidden");
    }

    let html = "";
    if (res.exact_matches.length > 0) {
      html += `
        <div>
          <h2 class="text-lg font-bold text-slate-900 mb-3">Exact Matches (${res.total_exact_matches})</h2>
          <div class="grid grid-cols-1 sm:grid-cols-2 gap-5">
            ${res.exact_matches.map((c) => renderPropertyCard(c, { showMatchBadge: true })).join("")}
          </div>
        </div>
      `;
    }
    if (res.near_matches.length > 0) {
      html += `
        <div>
          <h2 class="text-lg font-bold text-slate-900 mb-1">Near Matches (${res.total_near_matches})</h2>
          <p class="text-xs text-slate-500 mb-3">Relaxed within ±${Math.round(currentTolerance * 100)}% budget/area or ±1 room tolerance.</p>
          <div class="grid grid-cols-1 sm:grid-cols-2 gap-5">
            ${res.near_matches.map((c) => renderPropertyCard(c, { showMatchBadge: true })).join("")}
          </div>
        </div>
      `;
    }
    if (res.exact_matches.length === 0 && res.near_matches.length === 0) {
      html = `
        <div class="bg-white border border-slate-200 rounded-2xl p-10 text-center">
          <h3 class="text-lg font-bold text-slate-900">No Matching Houses Found</h3>
          <p class="mt-2 text-sm text-slate-600 max-w-md mx-auto">None of the 5,643 historical listings matched your current combination of filters. Use the relaxation buttons above or reset your filters.</p>
        </div>
      `;
    }
    resultsContainer.innerHTML = html;
  } catch (err) {
    statusBanner.className = "rounded-xl border border-rose-200 bg-rose-50 text-rose-800 p-4 text-sm";
    statusBanner.textContent = `Search error: ${err.message}`;
    statusBanner.classList.remove("hidden");
    resultsContainer.innerHTML = "";
  }
}

function applyRelaxation(action) {
  if (action === "budget_tolerance") {
    if (minPriceEl.value) minPriceEl.value = Math.round(Number(minPriceEl.value) * (1 - currentTolerance));
    if (maxPriceEl.value) maxPriceEl.value = Math.round(Number(maxPriceEl.value) * (1 + currentTolerance));
    updatePriceHint(minPriceEl, "min_price_hint");
    updatePriceHint(maxPriceEl, "max_price_hint");
  } else if (action === "clear_budget") {
    minPriceEl.value = "";
    maxPriceEl.value = "";
    updatePriceHint(minPriceEl, "min_price_hint");
    updatePriceHint(maxPriceEl, "max_price_hint");
  } else if (action === "clear_location") {
    nbEl.value = "";
    populateLocationsDropdown("");
    locEl.value = "";
  } else if (action === "clear_rooms") {
    bedsEl.value = "";
    bathsEl.value = "";
  } else if (action === "clear_area") {
    areaValEl.value = "";
  }
  executeSearch();
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  executeSearch();
});

document.getElementById("reset-btn").addEventListener("click", () => {
  form.reset();
  currentTolerance = 0.20;
  updatePriceHint(minPriceEl, "min_price_hint");
  updatePriceHint(maxPriceEl, "max_price_hint");
  refreshCityLocations().then(executeSearch);
});

loadMetadataAndLocations().catch((err) => {
  statusBanner.className = "rounded-xl border border-rose-200 bg-rose-50 text-rose-800 p-4 text-sm";
  statusBanner.textContent = `Failed to initialize filters: ${err.message}`;
  statusBanner.classList.remove("hidden");
});
