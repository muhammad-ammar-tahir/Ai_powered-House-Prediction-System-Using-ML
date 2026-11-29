"""
Stage 2 Exploratory Data Analysis (EDA) & Visualization Generator.

Generates the 15 required charts in reports/figures/ and prints quantitative
segment, correlation, outlier, and location-level statistics for documentation.

"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing import (
    SQFT_PER_MARLA,
    assign_dedup_group_ids,
    flag_outliers_iqr_and_domain,
    load_and_clean_dataset,
    split_train_test_group_aware,
)

FIGURES_DIR = ROOT_DIR / "reports" / "figures"

SEGMENT_ORDER = ["Lahore Buy", "Karachi Buy", "Lahore Rent", "Karachi Rent"]
CITY_PALETTE = {"Lahore": "#1d4ed8", "Karachi": "#0d9488"}
PURPOSE_PALETTE = {"Buy": "#2563eb", "Rent": "#f59e0b"}
SEGMENT_PALETTE = {
    "Lahore Buy": "#1d4ed8",
    "Karachi Buy": "#0d9488",
    "Lahore Rent": "#d97706",
    "Karachi Rent": "#dc2626",
}


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cbd5e1",
            "grid.color": "#e2e8f0",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def format_pkr_short(val: float, _pos: int | None = None) -> str:
    if val >= 1e9:
        return f"{val/1e9:.1f}B"
    if val >= 1e7:
        return f"{val/1e7:.1f}Cr"
    if val >= 1e5:
        return f"{val/1e5:.1f}L"
    if val >= 1e3:
        return f"{val/1e3:.0f}K"
    return f"{val:.0f}"


def save_fig(fig: plt.Figure, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_figures(df: pd.DataFrame, outlier_flags: pd.DataFrame) -> None:
    df = df.copy()
    df["size_marla_exact"] = df["size_sqft"] / SQFT_PER_MARLA
    df["log10_price"] = np.log10(df["price_pkr"])
    df["log10_sqft"] = np.log10(df["size_sqft"])

    # 1. Property distribution by city
    fig, ax = plt.subplots(figsize=(7, 4.5))
    city_counts = df["city"].value_counts()
    bars = ax.bar(city_counts.index, city_counts.values, color=[CITY_PALETTE[c] for c in city_counts.index], width=0.5)
    for bar, cnt in zip(bars, city_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, cnt + 45, f"{cnt:,} ({cnt/len(df)*100:.1f}%)", ha="center", fontweight="bold")
    ax.set_title("1. Property Distribution by City (n = 5,643)")
    ax.set_xlabel("City")
    ax.set_ylabel("Number of Listings")
    ax.set_ylim(0, city_counts.max() * 1.15)
    save_fig(fig, "01_city_distribution.png")

    # 2. Property distribution by purpose
    fig, ax = plt.subplots(figsize=(7, 4.5))
    purp_counts = df["purpose"].value_counts()
    bars = ax.bar(purp_counts.index, purp_counts.values, color=[PURPOSE_PALETTE[p] for p in purp_counts.index], width=0.5)
    for bar, cnt in zip(bars, purp_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, cnt + 55, f"{cnt:,} ({cnt/len(df)*100:.1f}%)", ha="center", fontweight="bold")
    ax.set_title("2. Property Distribution by Purpose (Buy vs Rent)")
    ax.set_xlabel("Listing Purpose")
    ax.set_ylabel("Number of Listings")
    ax.set_ylim(0, purp_counts.max() * 1.15)
    save_fig(fig, "02_purpose_distribution.png")

    # 3. Buy versus Rent distribution across cities
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ct = pd.crosstab(df["city"], df["purpose"])[["Buy", "Rent"]]
    ct.plot(kind="bar", ax=ax, color=[PURPOSE_PALETTE["Buy"], PURPOSE_PALETTE["Rent"]], width=0.55)
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=3, fontsize=9, fontweight="bold")
    ax.set_title("3. Buy vs Rent Listing Counts by City")
    ax.set_xlabel("City")
    ax.set_ylabel("Number of Listings")
    ax.tick_params(axis="x", rotation=0)
    ax.set_ylim(0, ct.values.max() * 1.18)
    ax.legend(title="Purpose")
    save_fig(fig, "03_buy_vs_rent_by_city.png")

    # 4. Price distribution (Buy and Rent separated due to 150x scale gap)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, purpose, title_suffix in zip(axes, ["Buy", "Rent"], ["Buy Listings (Clipped at P98 for Readability)", "Rent Listings (Clipped at P98 for Readability)"]):
        sub = df[df["purpose"] == purpose]
        cap = sub["price_pkr"].quantile(0.98)
        for city in ["Lahore", "Karachi"]:
            vals = sub.loc[(sub["city"] == city) & (sub["price_pkr"] <= cap), "price_pkr"]
            sns.histplot(vals, bins=35, kde=True, stat="density", alpha=0.4, label=city, color=CITY_PALETTE[city], ax=ax)
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(format_pkr_short))
        ax.set_title(f"4. Price Distribution — {title_suffix}")
        ax.set_xlabel("Price (PKR)")
        ax.set_ylabel("Density")
        ax.legend(title="City")
    save_fig(fig, "04_price_distribution.png")

    # 5. Log-transformed price distribution across all 4 segments
    fig, ax = plt.subplots(figsize=(10, 5))
    for seg in SEGMENT_ORDER:
        vals = df.loc[df["segment"] == seg, "log10_price"]
        sns.kdeplot(vals, fill=True, alpha=0.25, linewidth=2, label=f"{seg} (med={format_pkr_short(10**vals.median())})", color=SEGMENT_PALETTE[seg], ax=ax)
    ax.set_title("5. Log10-Transformed Price Distribution Across All 4 Market Segments")
    ax.set_xlabel("log10(Price in PKR)  [5 = 1 Lakh, 7 = 1 Crore, 8 = 10 Crore]")
    ax.set_ylabel("Density")
    ax.legend(title="Market Segment")
    save_fig(fig, "05_log_price_distribution.png")

    # 6. Property size distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    cap_marla = df["size_marla_exact"].quantile(0.98)
    for city in ["Lahore", "Karachi"]:
        vals = df.loc[(df["city"] == city) & (df["size_marla_exact"] <= cap_marla), "size_marla_exact"]
        sns.histplot(vals, bins=30, kde=True, stat="density", alpha=0.4, label=city, color=CITY_PALETTE[city], ax=axes[0])
    axes[0].set_title("6a. Property Size in Marla (Clipped at P98 = 44.1 Marla)")
    axes[0].set_xlabel("Property Area (Marla, 272.25 sq.ft/Marla)")
    axes[0].set_ylabel("Density")
    axes[0].legend(title="City")

    sns.boxplot(data=df, x="segment", y="log10_sqft", order=SEGMENT_ORDER, hue="segment", palette=SEGMENT_PALETTE, legend=False, ax=axes[1])
    axes[1].set_title("6b. Log10 Area (Sq. Ft.) Distribution by Segment")
    axes[1].set_xlabel("Market Segment")
    axes[1].set_ylabel("log10(Area in Sq. Ft.)")
    axes[1].tick_params(axis="x", rotation=15)
    save_fig(fig, "06_size_distribution.png")

    # 7. Price versus area (log-log scatter by segment)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, purpose in zip(axes, ["Buy", "Rent"]):
        sub = df[df["purpose"] == purpose]
        for city in ["Lahore", "Karachi"]:
            csub = sub[sub["city"] == city]
            ax.scatter(csub["log10_sqft"], csub["log10_price"], alpha=0.32, s=18, color=CITY_PALETTE[city], label=f"{city} (r={csub['log10_sqft'].corr(csub['log10_price']):.2f})")
            m, b = np.polyfit(csub["log10_sqft"], csub["log10_price"], 1)
            xs = np.linspace(csub["log10_sqft"].min(), csub["log10_sqft"].max(), 50)
            ax.plot(xs, m * xs + b, color=CITY_PALETTE[city], linewidth=2)
        ax.set_title(f"7. Log Price vs Log Area — {purpose} Market")
        ax.set_xlabel("log10(Area in Sq. Ft.)")
        ax.set_ylabel("log10(Price in PKR)")
        ax.legend(title="City (Pearson r)")
    save_fig(fig, "07_price_vs_area.png")

    # 8. Price versus bedrooms
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    for ax, purpose in zip(axes, ["Buy", "Rent"]):
        sub = df[(df["purpose"] == purpose) & (df["beds"].notna())].copy()
        sub["beds_int"] = sub["beds"].astype(int)
        sns.boxplot(data=sub, x="beds_int", y="log10_price", hue="city", palette=CITY_PALETTE, ax=ax, showfliers=False)
        ax.set_title(f"8. Log10 Price vs Bedrooms — {purpose}")
        ax.set_xlabel("Number of Bedrooms")
        ax.set_ylabel("log10(Price in PKR)")
        ax.legend(title="City")
    save_fig(fig, "08_price_vs_bedrooms.png")

    # 9. Price versus bathrooms
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    for ax, purpose in zip(axes, ["Buy", "Rent"]):
        sub = df[(df["purpose"] == purpose) & (df["baths"].notna())].copy()
        sub["baths_int"] = sub["baths"].astype(int)
        sns.boxplot(data=sub, x="baths_int", y="log10_price", hue="city", palette=CITY_PALETTE, ax=ax, showfliers=False)
        ax.set_title(f"9. Log10 Price vs Bathrooms — {purpose}")
        ax.set_xlabel("Number of Bathrooms")
        ax.set_ylabel("log10(Price in PKR)")
        ax.legend(title="City")
    save_fig(fig, "09_price_vs_bathrooms.png")

    # 10. Price comparison between Lahore and Karachi
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, purpose in zip(axes, ["Buy", "Rent"]):
        sub = df[df["purpose"] == purpose]
        sns.violinplot(data=sub, x="city", y="log10_price", hue="city", palette=CITY_PALETTE, legend=False, inner="quartile", ax=ax)
        for idx, city in enumerate(["Karachi", "Lahore"]):
            # Ensure label matches x-tick order
            pass
        xticks = [t.get_text() for t in ax.get_xticklabels()]
        for idx, city in enumerate(xticks):
            med = sub.loc[sub["city"] == city, "price_pkr"].median()
            ax.text(idx, np.log10(med) + 0.06, f"Med: {format_pkr_short(med)}", ha="center", fontweight="bold", color="#0f172a", bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.85))
        ax.set_title(f"10. Lahore vs Karachi Price Distribution ({purpose})")
        ax.set_xlabel("City")
        ax.set_ylabel("log10(Price in PKR)")
    save_fig(fig, "10_lahore_vs_karachi_price.png")

    # 11. Location-wise price distribution (top neighbourhoods by volume in Buy)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    for ax, city in zip(axes, ["Lahore", "Karachi"]):
        sub = df[(df["city"] == city) & (df["purpose"] == "Buy")]
        top_nbs = sub["neighbourhood"].value_counts().head(10).index.tolist()
        sub_top = sub[sub["neighbourhood"].isin(top_nbs)].copy()
        order = sub_top.groupby("neighbourhood")["price_per_marla"].median().sort_values(ascending=True).index.tolist()
        sns.boxplot(data=sub_top, y="neighbourhood", x="price_per_marla", order=order, color=CITY_PALETTE[city], showfliers=False, ax=ax)
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(format_pkr_short))
        ax.set_title(f"11. {city} Buy: Price per Marla Across Top 10 Neighbourhoods")
        ax.set_xlabel("Price per Marla (PKR)")
        ax.set_ylabel("Neighbourhood")
    save_fig(fig, "11_top_locations_price.png")

    # 12. Price distribution by property purpose
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=df, x="purpose", y="log10_price", hue="city", palette=CITY_PALETTE, ax=ax)
    ax.set_title("12. Price Distribution by Property Purpose (Buy vs Rent)")
    ax.set_xlabel("Purpose")
    ax.set_ylabel("log10(Price in PKR)")
    ax.legend(title="City")
    save_fig(fig, "12_price_by_purpose.png")

    # 13. Numerical correlation heatmap (Buy vs Rent separately)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    corr_cols = ["price_pkr", "log_price_pkr", "size_sqft", "log10_sqft", "beds", "baths"]
    labels = ["price_pkr", "log_price", "size_sqft", "log_sqft", "beds", "baths"]
    for ax, purpose in zip(axes, ["Buy", "Rent"]):
        corr = df.loc[df["purpose"] == purpose, corr_cols].corr()
        corr.index = labels
        corr.columns = labels
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, ax=ax)
        ax.set_title(f"13. Numerical Correlation Heatmap — {purpose}")
    save_fig(fig, "13_correlation_heatmap.png")

    # 14. Outlier investigation
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    df["log10_ppm"] = np.log10(df["price_per_marla"])
    sns.boxplot(data=df, x="segment", y="log10_ppm", order=SEGMENT_ORDER, hue="segment", palette=SEGMENT_PALETTE, legend=False, ax=axes[0])
    axes[0].set_title("14a. Price per Marla Outliers by Segment (log10 PKR/Marla)")
    axes[0].set_xlabel("Segment")
    axes[0].set_ylabel("log10(PKR per Marla)")
    axes[0].tick_params(axis="x", rotation=15)

    is_special = outlier_flags["extreme_area_gt100_marla"] | outlier_flags["commercial_or_industrial_title"]
    normal_df = df[~is_special]
    special_df = df[is_special]
    axes[1].scatter(normal_df["log10_sqft"], normal_df["log10_price"], alpha=0.25, s=14, color="#64748b", label=f"Standard Residential (n={len(normal_df):,})")
    axes[1].scatter(special_df["log10_sqft"], special_df["log10_price"], alpha=0.75, s=26, color="#dc2626", marker="^", label=f">100 Marla / Commercial Title (n={len(special_df):,})")
    axes[1].set_title("14b. Extreme Area & Commercial-Keyword Outliers")
    axes[1].set_xlabel("log10(Area in Sq. Ft.)")
    axes[1].set_ylabel("log10(Price in PKR)")
    axes[1].legend()
    save_fig(fig, "14_outlier_investigation.png")

    # 15. Price per Marla analysis
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    for ax, purpose in zip(axes, ["Buy", "Rent"]):
        sub = df[df["purpose"] == purpose]
        cap = sub["price_per_marla"].quantile(0.98)
        for city in ["Lahore", "Karachi"]:
            vals = sub.loc[(sub["city"] == city) & (sub["price_per_marla"] <= cap), "price_per_marla"]
            sns.kdeplot(vals, fill=True, alpha=0.3, linewidth=2, label=f"{city} (med={format_pkr_short(sub.loc[sub['city']==city, 'price_per_marla'].median())}/M)", color=CITY_PALETTE[city], ax=ax)
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(format_pkr_short))
        ax.set_title(f"15. Price per Marla Distribution — {purpose} (<= P98)")
        ax.set_xlabel("Price per Marla (PKR)")
        ax.set_ylabel("Density")
        ax.legend(title="City")
    save_fig(fig, "15_price_per_marla_analysis.png")


def print_eda_summary(df: pd.DataFrame, outlier_flags: pd.DataFrame) -> None:
    print("=" * 80)
    print("STAGE 2 EDA & PREPROCESSING VERIFICATION SUMMARY")
    print("=" * 80)

    print("\n--- SEGMENT SUMMARY ---")
    for seg in SEGMENT_ORDER:
        g = df[df["segment"] == seg]
        print(
            f"{seg:13s} | n={len(g):4d} | "
            f"Price med={g['price_pkr'].median():12,.0f} (IQR={g['price_pkr'].quantile(0.75)-g['price_pkr'].quantile(0.25):12,.0f}) | "
            f"Size med={g['size_sqft'].median()/SQFT_PER_MARLA:5.1f} M | "
            f"PKR/Marla med={g['price_per_marla'].median():10,.0f}"
        )

    print("\n--- OUTLIER DIAGNOSTICS ---")
    for col in outlier_flags.columns:
        print(f"  {col:34s}: {int(outlier_flags[col].sum()):4d} ({outlier_flags[col].mean()*100:5.2f}%)")

    print("\n--- TOP 5 & BOTTOM 5 NEIGHBOURHOODS BY MEDIAN BUY PRICE/MARLA (n >= 10) ---")
    for city in ["Lahore", "Karachi"]:
        sub = df[(df["city"] == city) & (df["purpose"] == "Buy")]
        agg = sub.groupby("neighbourhood").agg(n=("price_per_marla", "count"), med_ppm=("price_per_marla", "median"))
        agg = agg[agg["n"] >= 10].sort_values("med_ppm", ascending=False)
        print(f"\n[{city} Buy] Eligible neighbourhoods (n>=10): {len(agg)}")
        print("  Top 5:", agg.head(5).to_dict("index"))
        print("  Bottom 5:", agg.tail(5).to_dict("index"))

    print("\n--- LEAKAGE-SAFE TRAIN/TEST SPLIT VERIFICATION ---")
    groups = assign_dedup_group_ids(df)
    train_df, test_df = split_train_test_group_aware(df, test_size=0.2, random_state=42)
    train_groups = set(groups.loc[train_df.index])
    test_groups = set(groups.loc[test_df.index])
    overlap_groups = train_groups.intersection(test_groups)
    print(f"Total rows={len(df)} | Train={len(train_df)} ({len(train_df)/len(df)*100:.1f}%) | Test={len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
    print(f"Duplicate-group overlap between Train and Test: {len(overlap_groups)} (must be 0)")
    print("Test segment counts:", test_df["segment"].value_counts().to_dict())
    train_locs = set(train_df["city_location"])
    test_locs = set(test_df["city_location"])
    unseen_test_rows = int((~test_df["city_location"].isin(train_locs)).sum())
    print(f"Unseen city_location values in Test: {len(test_locs - train_locs)} locations covering {unseen_test_rows} / {len(test_df)} test rows ({unseen_test_rows/len(test_df)*100:.2f}%)")


def main() -> None:
    setup_style()
    df = load_and_clean_dataset()
    outlier_flags = flag_outliers_iqr_and_domain(df)
    generate_figures(df, outlier_flags)
    print_eda_summary(df, outlier_flags)
    print(f"\nSaved 15 figures to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
