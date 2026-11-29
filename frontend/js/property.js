import { apiRequest, escapeHTML, formatPKRExact, housePlaceholderSVG, renderPropertyCard, wireMobileNav } from "./api.js";

wireMobileNav();

const container = document.getElementById("detail-container");
const similarSection = document.getElementById("similar-section");
const similarGrid = document.getElementById("similar-grid");

async function loadProperty() {
  const params = new URLSearchParams(window.location.search);
  const id = params.get("id");
  if (!id) {
    container.innerHTML = `<div class="bg-white border border-slate-200 rounded-2xl p-8 text-center text-sm text-slate-600">No listing ID provided. <a href="search.html" class="text-teal-700 font-semibold underline">Browse listings</a>.</div>`;
    return;
  }

  try {
    const res = await apiRequest(`/properties/${encodeURIComponent(id)}`);
    const p = res.property;

    container.innerHTML = `
      <div class="bg-white border border-slate-200 rounded-2xl overflow-hidden shadow-sm fade-in">
        ${housePlaceholderSVG(p.city, p.purpose)}
        <div class="p-6 sm:p-8">
          <div class="flex flex-wrap items-start justify-between gap-4">
            <div>
              <div class="flex flex-wrap items-center gap-2 mb-2">
                <span class="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-slate-900 text-white">${escapeHTML(p.purpose)}</span>
                <span class="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-teal-50 text-teal-800 border border-teal-200">${escapeHTML(p.property_type)}</span>
                <span class="text-xs text-slate-500">Listing ID: #${p.listing_id}</span>
              </div>
              <h1 class="text-xl sm:text-2xl font-bold text-slate-900">${escapeHTML(p.title)}</h1>
              <p class="mt-1 text-sm text-slate-600">${escapeHTML(p.location)}, ${escapeHTML(p.city)}</p>
            </div>
            <div class="text-left sm:text-right">
              <div class="text-2xl sm:text-3xl font-extrabold text-teal-700">${escapeHTML(p.price)}</div>
              <div class="text-xs text-slate-500 mt-0.5">${formatPKRExact(p.price_pkr)}</div>
            </div>
          </div>

          <div class="mt-6 grid grid-cols-2 sm:grid-cols-4 gap-4 border-y border-slate-100 py-5 text-sm">
            <div>
              <div class="text-xs text-slate-500">Area</div>
              <div class="font-bold text-slate-900 mt-0.5">${escapeHTML(p.size)}</div>
              <div class="text-[11px] text-slate-500">${p.size_marla} Marla · ${p.size_sqft.toLocaleString()} sq.ft</div>
            </div>
            <div>
              <div class="text-xs text-slate-500">Bedrooms</div>
              <div class="font-bold text-slate-900 mt-0.5">${p.beds != null ? p.beds : "Not Specified"}</div>
            </div>
            <div>
              <div class="text-xs text-slate-500">Bathrooms</div>
              <div class="font-bold text-slate-900 mt-0.5">${p.baths != null ? p.baths : "Not Specified"}</div>
            </div>
            <div>
              <div class="text-xs text-slate-500">Neighbourhood</div>
              <div class="font-bold text-slate-900 mt-0.5">${escapeHTML(p.neighbourhood)}</div>
              <div class="text-[11px] text-slate-500">${escapeHTML(p.sub_location)}</div>
            </div>
          </div>

          <div class="mt-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div class="text-xs text-slate-500">
              <div>Snapshot added: <strong>${escapeHTML(p.added)}</strong> · Scraped: <strong>${escapeHTML(p.scraped_at)}</strong></div>
              <div class="mt-1">${escapeHTML(res.historical_notice)}</div>
            </div>
            <a href="${escapeHTML(p.source_url)}" target="_blank" rel="noopener noreferrer" class="inline-flex items-center justify-center px-5 py-2.5 rounded-xl bg-slate-900 hover:bg-teal-700 text-white text-xs font-semibold transition-colors shrink-0">
              Open Original Zameen.com Link ↗
            </a>
          </div>
        </div>
      </div>
    `;

    if (res.similar_properties && res.similar_properties.length > 0) {
      similarSection.classList.remove("hidden");
      similarGrid.innerHTML = res.similar_properties.map((c) => renderPropertyCard(c)).join("");
    }
  } catch (err) {
    container.innerHTML = `<div class="bg-rose-50 border border-rose-200 rounded-2xl p-6 text-sm text-rose-700">Failed to load listing: ${escapeHTML(err.message)}</div>`;
  }
}

loadProperty();
