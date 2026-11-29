import { apiRequest, renderPropertyCard, wireMobileNav } from "./api.js";

wireMobileNav();

// Hero Buy/Rent toggle
const purposeInput = document.getElementById("hero-purpose");
document.querySelectorAll(".hero-purpose-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const val = btn.getAttribute("data-purpose");
    purposeInput.value = val;
    document.querySelectorAll(".hero-purpose-btn").forEach((b) => {
      const active = b.getAttribute("data-purpose") === val;
      b.className = active
        ? "hero-purpose-btn px-4 py-1.5 rounded-lg text-xs font-semibold bg-slate-900 text-white"
        : "hero-purpose-btn px-4 py-1.5 rounded-lg text-xs font-semibold bg-slate-100 text-slate-700 hover:bg-slate-200";
    });
  });
});

// Hero quick search redirect
document.getElementById("hero-search-form")?.addEventListener("submit", (e) => {
  e.preventDefault();
  const params = new URLSearchParams();
  params.set("purpose", purposeInput.value || "Buy");
  params.set("city", document.getElementById("hero-city").value || "Lahore");
  const maxP = document.getElementById("hero-max-price").value.trim();
  const beds = document.getElementById("hero-beds").value;
  if (maxP) params.set("max_price", maxP);
  if (beds) params.set("beds", beds);
  window.location.href = `search.html?${params.toString()}`;
});

async function loadShowcase() {
  const featuredGrid = document.getElementById("featured-grid");
  const latestGrid = document.getElementById("latest-grid");
  try {
    const [showcase, meta] = await Promise.all([
      apiRequest("/listings/showcase?limit=4"),
      apiRequest("/metadata"),
    ]);

    featuredGrid.innerHTML = showcase.featured.map((item) => renderPropertyCard(item)).join("");
    latestGrid.innerHTML = showcase.latest.map((item) => renderPropertyCard(item)).join("");

    const buyR2 = meta?.model_metadata?.models?.Buy?.test_metrics?.r2;
    const rentR2 = meta?.model_metadata?.models?.Rent?.test_metrics?.r2;
    if (buyR2 != null) document.getElementById("stat-buy-r2").textContent = buyR2.toFixed(3);
    if (rentR2 != null) document.getElementById("stat-rent-r2").textContent = rentR2.toFixed(3);
  } catch (err) {
    const errBox = `<div class="col-span-full p-4 rounded-xl bg-rose-50 border border-rose-200 text-sm text-rose-700">Unable to load listings from backend API: ${err.message}</div>`;
    featuredGrid.innerHTML = errBox;
    latestGrid.innerHTML = errBox;
  }
}

loadShowcase();
