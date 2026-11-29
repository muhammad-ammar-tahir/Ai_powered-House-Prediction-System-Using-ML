/**
 * PropertyAI Shared API Client & UI Utilities
 */

const API_BASE =
  window.location.port === "8000" || window.location.hostname !== ""
    ? window.location.origin
    : "http://127.0.0.1:8000";

export async function apiRequest(path, options = {}) {
  const url = path.startsWith("http") ? path : `${API_BASE}${path}`;
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data?.detail
      ? typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail)
      : `Request failed (${res.status})`;
    throw new Error(detail);
  }
  return data;
}

export function formatPKRShort(amount) {
  const num = Number(amount);
  if (!Number.isFinite(num)) return "—";
  if (num >= 1_000_000_000) return `PKR ${(num / 1_000_000_000).toFixed(2)} Arab`;
  if (num >= 10_000_000) return `PKR ${(num / 10_000_000).toFixed(2)} Crore`;
  if (num >= 100_000) return `PKR ${(num / 100_000).toFixed(2)} Lakh`;
  if (num >= 1_000) return `PKR ${(num / 1_000).toFixed(1)} Thousand`;
  return `PKR ${num.toLocaleString("en-PK")}`;
}

export function formatPKRExact(amount) {
  const num = Number(amount);
  if (!Number.isFinite(num)) return "—";
  return `PKR ${Math.round(num).toLocaleString("en-PK")}`;
}

export function escapeHTML(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function housePlaceholderSVG(city, purpose) {
  const bg = city === "Karachi" ? "#ecfeff" : "#eff6ff";
  const accent = city === "Karachi" ? "#0d9488" : "#1d4ed8";
  const badge = purpose === "Rent" ? "FOR RENT" : "FOR SALE";
  return `
    <div class="relative h-40 w-full flex items-center justify-center overflow-hidden rounded-t-xl border-b border-slate-100" style="background:${bg}">
      <svg viewBox="0 0 180 100" class="w-36 h-24 opacity-90" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <path d="M24 52L90 14L156 52" stroke="${accent}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M40 46V88H140V46" fill="#ffffff" stroke="${accent}" stroke-width="3" stroke-linejoin="round"/>
        <rect x="78" y="58" width="24" height="30" rx="2" fill="${bg}" stroke="${accent}" stroke-width="2.5"/>
        <rect x="50" y="56" width="18" height="16" rx="2" fill="${bg}" stroke="${accent}" stroke-width="2"/>
        <rect x="112" y="56" width="18" height="16" rx="2" fill="${bg}" stroke="${accent}" stroke-width="2"/>
      </svg>
      <span class="absolute top-3 left-3 px-2.5 py-0.5 text-[11px] font-semibold tracking-wide rounded-full bg-white/90 text-slate-800 border border-slate-200">${escapeHTML(city)} · ${badge}</span>
      <span class="absolute bottom-2 right-3 text-[10px] font-medium text-slate-500">Illustrative House Icon</span>
    </div>
  `;
}

export function renderPropertyCard(item, options = {}) {
  const { showMatchBadge = false, showPriceDiff = false } = options;
  const bedsText = item.beds != null ? `${item.beds} Beds` : "Beds N/A";
  const bathsText = item.baths != null ? `${item.baths} Baths` : "Baths N/A";

  let badgeHTML = "";
  if (showMatchBadge && item.match_type) {
    const isExact = item.match_type === "exact_match";
    const cls = isExact
      ? "bg-emerald-50 text-emerald-700 border-emerald-200"
      : "bg-amber-50 text-amber-800 border-amber-200";
    const label = isExact ? "Exact Match" : "Near Match";
    badgeHTML = `<span class="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium border ${cls}">${label}</span>`;
  }

  let diffHTML = "";
  if (showPriceDiff && item.price_diff_pct != null) {
    const sign = item.price_diff_pct >= 0 ? "+" : "";
    const cls =
      Math.abs(item.price_diff_pct) <= 15
        ? "text-emerald-700 bg-emerald-50"
        : "text-slate-700 bg-slate-100";
    diffHTML = `<span class="text-xs font-medium px-2 py-0.5 rounded ${cls}">${sign}${item.price_diff_pct.toFixed(1)}% vs estimate</span>`;
  }

  const reasonsHTML =
    item.match_reasons && item.match_reasons.length > 0
      ? `<div class="mt-3 flex flex-wrap gap-1.5">${item.match_reasons
          .slice(0, 3)
          .map(
            (r) =>
              `<span class="text-[11px] px-2 py-0.5 rounded bg-slate-100 text-slate-600">${escapeHTML(r)}</span>`
          )
          .join("")}</div>`
      : "";

  return `
    <article class="property-card flex flex-col justify-between overflow-hidden fade-in">
      <div>
        ${housePlaceholderSVG(item.city, item.purpose)}
        <div class="p-4">
          <div class="flex items-center justify-between gap-2 mb-1.5">
            <span class="text-lg font-bold text-slate-900">${escapeHTML(item.price)}</span>
            ${badgeHTML || diffHTML}
          </div>
          <h3 class="text-sm font-semibold text-slate-800 line-clamp-2 min-h-[2.5rem]" title="${escapeHTML(item.title)}">${escapeHTML(item.title)}</h3>
          <p class="mt-1.5 text-xs text-slate-600 truncate" title="${escapeHTML(item.location)}">${escapeHTML(item.location)}</p>
          <div class="mt-3 pt-3 border-t border-slate-100 grid grid-cols-3 gap-2 text-xs text-slate-700">
            <div><span class="font-semibold">${escapeHTML(bedsText)}</span></div>
            <div><span class="font-semibold">${escapeHTML(bathsText)}</span></div>
            <div class="text-right"><span class="font-semibold">${escapeHTML(item.size)}</span></div>
          </div>
          ${reasonsHTML}
        </div>
      </div>
      <div class="px-4 pb-4 pt-1 flex items-center justify-between gap-2">
        <a href="property.html?id=${encodeURIComponent(item.listing_id)}" class="flex-1 text-center py-2 px-3 rounded-lg bg-slate-900 hover:bg-teal-700 text-white text-xs font-semibold transition-colors">
          View Details
        </a>
        <a href="${escapeHTML(item.source_url)}" target="_blank" rel="noopener noreferrer" class="py-2 px-3 rounded-lg border border-slate-200 hover:bg-slate-50 text-slate-600 text-xs font-medium transition-colors" title="Original Zameen.com Snapshot Link">
          Source
        </a>
      </div>
    </article>
  `;
}

export function wireMobileNav() {
  const btn = document.getElementById("mobile-menu-btn");
  const menu = document.getElementById("mobile-menu");
  if (btn && menu) {
    btn.addEventListener("click", () => {
      menu.classList.toggle("hidden");
    });
  }
}
