"""
Data Cleaning & Visualization Project
=====================================
Pipeline: raw messy data -> audit -> clean -> visualize -> dashboard -> report

Run:   python data_cleaning_project.py                 (uses a built-in messy sample dataset)
       python data_cleaning_project.py my_data.csv     (audit-only mode for your own CSV, see audit())

Requires: pandas, numpy, matplotlib, seaborn
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

OUT = Path("output")
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
LOG = []  # cleaning log: every step is recorded for the report


def log(msg):
    LOG.append(msg)
    print("  -", msg)


# ----------------------------------------------------------------------
# 1. RAW DATA (synthetic e-commerce orders with realistic problems)
# ----------------------------------------------------------------------
def generate_raw_data(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    categories = {"Electronics": (150, 60), "Clothing": (40, 15), "Home": (70, 25),
                  "Beauty": (25, 8), "Sports": (55, 20)}
    cat = rng.choice(list(categories), n, p=[.22, .28, .2, .15, .15])
    price = np.array([max(5, rng.normal(*categories[c])) for c in cat]).round(2)
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    # seasonality: more orders in Nov/Dec
    boost = rng.random(n) < 0.15
    dates = pd.Series(dates)
    dates[boost] = pd.to_datetime("2025-11-01") + pd.to_timedelta(rng.integers(0, 60, boost.sum()), unit="D")

    fmts = ["%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y"]
    date_str = [d.strftime(fmts[i]) for d, i in zip(dates, rng.integers(0, 3, n))]

    region = rng.choice(["North", "South", "East", "West"], n)
    df = pd.DataFrame({
        "order_id": np.arange(1001, 1001 + n),
        "order_date": date_str,
        "customer_name": [f"Customer {i}" for i in rng.integers(1, 600, n)],
        "region": region,
        "category": cat,
        "unit_price": price,
        "quantity": rng.integers(1, 6, n),
        "discount_pct": rng.choice([0, 5, 10, 15, 20], n, p=[.5, .2, .15, .1, .05]),
        "payment_method": rng.choice(["Credit Card", "UPI", "Cash", "Debit Card"], n),
        "customer_age": rng.normal(36, 11, n).round().clip(18, 75),
        "rating": rng.choice([1, 2, 3, 4, 5], n, p=[.05, .08, .17, .35, .35]).astype(float),
        "delivery_days": rng.integers(1, 10, n).astype(float),
    })

    # ---- inject problems ----
    for col, frac in [("customer_age", .08), ("rating", .12), ("delivery_days", .05),
                      ("region", .04), ("payment_method", .03), ("unit_price", .02)]:
        df.loc[rng.random(n) < frac, col] = np.nan
    # inconsistent text
    df["region"] = df["region"].apply(lambda v: v if pd.isna(v) else rng.choice(
        [v, v.lower(), v.upper(), f" {v} ", v[:-1] + "h" if v == "North" else v]))
    df["category"] = df["category"].apply(lambda v: rng.choice([v, v.lower(), v + " "]) if rng.random() < .15 else v)
    # outliers & invalid values
    idx = rng.choice(n, 25, replace=False)
    df.loc[idx, "unit_price"] = df.loc[idx, "unit_price"] * rng.integers(20, 100, 25)
    df.loc[rng.choice(n, 8, replace=False), "customer_age"] = rng.choice([0, 150, 250, -5], 8)
    df.loc[rng.choice(n, 6, replace=False), "quantity"] = -1
    df.loc[rng.choice(n, 5, replace=False), "rating"] = 9
    # duplicates
    dups = df.sample(60, random_state=1)
    df = pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=3).reset_index(drop=True)
    return df


# ----------------------------------------------------------------------
# 2. AUDIT
# ----------------------------------------------------------------------
def audit(df, title="RAW"):
    print(f"\n=== {title} AUDIT ===")
    print(f"shape: {df.shape}")
    print(f"duplicate rows: {df.duplicated().sum()}")
    miss = df.isna().sum()
    print("missing values:\n", miss[miss > 0].to_string())
    print("\n", df.describe().T[["count", "mean", "min", "max"]].round(2).to_string())


# ----------------------------------------------------------------------
# 3. CLEANING
# ----------------------------------------------------------------------
def parse_dates(s):
    out = pd.Series(pd.NaT, index=s.index)
    for fmt in ["%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y"]:
        mask = out.isna()
        out[mask] = pd.to_datetime(s[mask], format=fmt, errors="coerce")
    return out


def clean(raw):
    df = raw.copy()
    print("\n=== CLEANING ===")

    # a) duplicates
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log(f"Removed {n0 - len(df)} duplicate rows")

    # b) text standardisation
    for col in ["region", "category", "payment_method", "customer_name"]:
        df[col] = df[col].str.strip().str.title()
    df["region"] = df["region"].replace({"Norte": "North", "Nort": "North", "Noroh": "North"})
    df.loc[~df["region"].isin(["North", "South", "East", "West"]) & df["region"].notna(), "region"] = np.nan
    log("Trimmed whitespace and standardised case in text columns; fixed region typos")

    # c) dates
    df["order_date"] = parse_dates(df["order_date"])
    bad = df["order_date"].isna().sum()
    df = df.dropna(subset=["order_date"])
    log(f"Parsed 3 mixed date formats into datetime; dropped {bad} unparseable dates")

    # d) invalid values -> NaN (domain rules)
    rules = {
        "customer_age": (df["customer_age"] < 18) | (df["customer_age"] > 100),
        "quantity": df["quantity"] <= 0,
        "rating": ~df["rating"].between(1, 5),
    }
    for col, mask in rules.items():
        cnt = (mask & df[col].notna()).sum()
        df.loc[mask, col] = np.nan
        log(f"Set {cnt} impossible values in '{col}' to missing (domain rules)")

    # e) outliers: IQR rule on unit_price within each category
    def iqr_mask(g):
        q1, q3 = g.quantile([.25, .75])
        iqr = q3 - q1
        return (g < q1 - 3 * iqr) | (g > q3 + 3 * iqr)
    out_mask = df.groupby("category")["unit_price"].transform(iqr_mask).fillna(False).astype(bool)
    df["price_was_outlier"] = out_mask
    df.loc[out_mask, "unit_price"] = np.nan  # treat as missing, then impute
    log(f"Flagged {out_mask.sum()} extreme unit_price outliers (3xIQR per category) and re-imputed them")

    # f) imputation
    df["unit_price"] = df["unit_price"].fillna(df.groupby("category")["unit_price"].transform("median"))
    for col in ["customer_age", "delivery_days", "rating"]:
        df[col] = df[col].fillna(df[col].median())
    df["quantity"] = df["quantity"].fillna(df["quantity"].median())
    for col in ["region", "payment_method", "category"]:
        df[col] = df[col].fillna("Unknown")
    log("Imputed numeric gaps with (group) medians; categorical gaps labelled 'Unknown'")

    # g) types + feature engineering
    df["customer_age"] = df["customer_age"].astype(int)
    df["quantity"] = df["quantity"].astype(int)
    df["revenue"] = (df["unit_price"] * df["quantity"] * (1 - df["discount_pct"] / 100)).round(2)
    df["month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()
    df["age_group"] = pd.cut(df["customer_age"], [17, 25, 35, 45, 55, 100],
                             labels=["18-25", "26-35", "36-45", "46-55", "56+"])
    log("Fixed dtypes and engineered revenue, month, age_group")
    return df


# ----------------------------------------------------------------------
# 4. VISUALISATION
# ----------------------------------------------------------------------
def before_after_plots(raw, clean_df):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    # missing values (raw)
    miss = (raw.isna().mean() * 100).sort_values(ascending=False)
    miss = miss[miss > 0]
    sns.barplot(x=miss.values, y=miss.index, ax=ax[0], color="#d1495b")
    ax[0].set(title="Missing values in raw data (%)", xlabel="% missing", ylabel="")
    # outliers before/after
    r = raw[["unit_price"]].assign(stage="Before")
    c = clean_df[["unit_price"]].assign(stage="After")
    sns.boxplot(data=pd.concat([r, c], ignore_index=True), x="stage", y="unit_price", ax=ax[1])
    ax[1].set(title="Unit price outliers: before vs after", xlabel="", ylabel="Unit price")
    # age distribution before/after
    sns.histplot(raw["customer_age"].dropna(), bins=30, color="#d1495b", label="Before", ax=ax[2], alpha=.6)
    sns.histplot(clean_df["customer_age"], bins=30, color="#2a9d8f", label="After", ax=ax[2], alpha=.6)
    ax[2].set(title="Customer age: before vs after", xlabel="Age")
    ax[2].legend()
    plt.tight_layout()
    plt.savefig(OUT / "01_before_after_cleaning.png", dpi=140)
    plt.close()


def dashboard(df):
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[.35, 1, 1])
    fig.suptitle("E-Commerce Sales Dashboard (2025)", fontsize=22, fontweight="bold", y=.98)

    # KPI strip
    kpis = [("Total Revenue", f"${df.revenue.sum():,.0f}"),
            ("Orders", f"{len(df):,}"),
            ("Avg Order Value", f"${df.revenue.mean():,.2f}"),
            ("Avg Rating", f"{df.rating.mean():.2f} / 5")]
    ax = fig.add_subplot(gs[0, :]); ax.axis("off")
    for i, (k, v) in enumerate(kpis):
        x = .125 + i * .25
        ax.text(x, .62, v, ha="center", fontsize=24, fontweight="bold", color="#264653")
        ax.text(x, .15, k, ha="center", fontsize=12, color="gray")

    # monthly revenue
    ax = fig.add_subplot(gs[1, :2])
    m = df.groupby("month")["revenue"].sum()
    ax.plot(m.index, m.values, marker="o", lw=2.5, color="#264653")
    ax.fill_between(m.index, m.values, alpha=.15, color="#264653")
    ax.set(title="Monthly revenue", ylabel="Revenue ($)")
    ax.tick_params(axis="x", rotation=30)

    # category revenue
    ax = fig.add_subplot(gs[1, 2])
    c = df.groupby("category")["revenue"].sum().sort_values()
    c.plot.barh(ax=ax, color=sns.color_palette("viridis", len(c)))
    ax.set(title="Revenue by category", xlabel="Revenue ($)", ylabel="")

    # heatmap region x category
    ax = fig.add_subplot(gs[2, 0])
    pv = df[df.region != "Unknown"].pivot_table(index="region", columns="category", values="revenue", aggfunc="sum")
    sns.heatmap(pv / 1000, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax, cbar=False)
    ax.set(title="Revenue ($K): region x category", xlabel="", ylabel="")
    ax.tick_params(axis="x", rotation=30)

    # discount vs avg rating / delivery
    ax = fig.add_subplot(gs[2, 1])
    d = df.groupby("delivery_days")["rating"].mean()
    ax.plot(d.index, d.values, marker="o", color="#e76f51", lw=2)
    ax.set(title="Slower delivery, lower rating?", xlabel="Delivery days", ylabel="Avg rating")

    # age group revenue
    ax = fig.add_subplot(gs[2, 2])
    a = df.groupby("age_group", observed=True)["revenue"].mean()
    sns.barplot(x=a.index, y=a.values, ax=ax, color="#2a9d8f")
    ax.set(title="Avg order value by age group", xlabel="", ylabel="Avg revenue ($)")

    plt.tight_layout(rect=[0, 0, 1, .96])
    plt.savefig(OUT / "02_dashboard.png", dpi=140)
    plt.close()


def correlation_plot(df):
    num = df[["unit_price", "quantity", "discount_pct", "customer_age", "rating", "delivery_days", "revenue"]]
    plt.figure(figsize=(7.5, 6))
    sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation matrix (cleaned data)")
    plt.tight_layout()
    plt.savefig(OUT / "03_correlations.png", dpi=140)
    plt.close()


# ----------------------------------------------------------------------
# 5. STORYTELLING / REPORT
# ----------------------------------------------------------------------
def write_report(raw, df):
    top_cat = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
    m = df.groupby("month")["revenue"].sum()
    top_region = df[df.region != "Unknown"].groupby("region")["revenue"].sum().sort_values(ascending=False)
    corr = df["delivery_days"].corr(df["rating"])
    peak = m.idxmax().strftime("%B")

    lines = [
        "# Data Cleaning & Visualization Report", "",
        "## 1. Dataset", f"- Raw: {raw.shape[0]:,} rows x {raw.shape[1]} columns",
        f"- Clean: {df.shape[0]:,} rows", "",
        "## 2. Cleaning steps", *[f"- {x}" for x in LOG], "",
        "## 3. Key findings",
        f"- **{top_cat.index[0]}** is the top category with ${top_cat.iloc[0]:,.0f} "
        f"({top_cat.iloc[0] / top_cat.sum():.0%} of revenue), even though it is not the most-ordered category.",
        f"- Revenue peaks in **{peak}** (${m.max():,.0f}), roughly {m.max() / m.median():.1f}x the median month: a clear holiday-season effect.",
        f"- **{top_region.index[0]}** is the strongest region; **{top_region.index[-1]}** the weakest.",
        f"- Delivery time vs rating correlation is {corr:.2f}; "
        + ("there is little evidence that slower delivery hurts ratings in this data." if abs(corr) < .1
           else "delivery speed is linked to ratings."),
        "", "## 4. Recommendations",
        f"- Prioritise inventory and ad spend for {top_cat.index[0]} ahead of {peak}.",
        f"- Investigate why {top_region.index[-1]} lags (marketing reach, logistics).",
        "- Add input validation at data entry (age range, rating 1-5, positive quantity) to prevent the issues fixed here.",
        "", "## 5. Outputs",
        "- `output/01_before_after_cleaning.png`, `output/02_dashboard.png`, `output/03_correlations.png`",
        "- `output/raw_orders.csv`, `output/clean_orders.csv`",
    ]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------
def main():
    if len(sys.argv) > 1:  # audit your own dataset first, then adapt clean() to it
        raw = pd.read_csv(sys.argv[1])
        audit(raw, "YOUR DATA")
        print("\nAdapt clean() to the issues shown above, then re-run.")
        return
    raw = generate_raw_data()
    raw.to_csv(OUT / "raw_orders.csv", index=False)
    audit(raw, "RAW")
    df = clean(raw)
    audit(df.drop(columns=["price_was_outlier"]), "CLEAN")
    df.to_csv(OUT / "clean_orders.csv", index=False)
    before_after_plots(raw, df)
    dashboard(df)
    correlation_plot(df)
    write_report(raw, df)
    print(f"\nDone. See the '{OUT}' folder.")


if __name__ == "__main__":
    main()
