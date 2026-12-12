from pathlib import Path
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

API_URL = "https://dummyjson.com/products"
OUTPUT_DIR = Path("output")


def fetch_data(limit: int = 100) -> pd.DataFrame:
    """Fetch product data from the REST API and return a DataFrame."""
    response = requests.get(API_URL, params={"limit": limit}, timeout=15)
    response.raise_for_status()
    payload = response.json()
    return pd.json_normalize(payload["products"])


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Select key columns, handle missing values, and add derived metrics."""
    columns = ["id", "title", "category", "price", "discountPercentage", "rating", "stock"]
    df = df[columns].copy()

    df = df.drop_duplicates(subset=["id"]).dropna(subset=["title", "category"])

    numeric_cols = ["price", "discountPercentage", "rating", "stock"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    df["effective_price"] = (df["price"] * (1 - df["discountPercentage"] / 100)).round(2)
    df["inventory_value"] = (df["effective_price"] * df["stock"]).round(2)
    return df


def analyze_data(df: pd.DataFrame) -> dict:
    """Compute overall KPIs and category-level aggregations."""
    category_stats = (
        df.groupby("category")
        .agg(
            product_count=("id", "count"),
            avg_price=("effective_price", "mean"),
            avg_rating=("rating", "mean"),
            total_inventory_value=("inventory_value", "sum"),
        )
        .round(2)
        .sort_values(by="total_inventory_value", ascending=False)
    )

    return {
        "total_products": len(df),
        "mean_price": round(float(np.mean(df["effective_price"])), 2),
        "median_price": round(float(np.median(df["effective_price"])), 2),
        "avg_rating": round(float(np.mean(df["rating"])), 2),
        "total_inventory_value": round(float(df["inventory_value"].sum()), 2),
        "top_rated": df.nlargest(5, "rating")[["title", "category", "rating", "effective_price"]],
        "category_stats": category_stats,
    }


def generate_plots(df: pd.DataFrame, category_stats: pd.DataFrame) -> None:
    """Create and save Matplotlib/Seaborn charts to the output folder."""
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(10, 5))
    top_cats = category_stats.head(10).reset_index()
    sns.barplot(
        data=top_cats,
        x="avg_price",
        y="category",
        hue="category",
        palette="mako",
        legend=False,
    )
    plt.title("Top 10 Categories by Average Effective Price")
    plt.xlabel("Average Price ($)")
    plt.ylabel("Category")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "avg_price_by_category.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="effective_price",
        y="rating",
        hue="category",
        legend=False,
        alpha=0.75,
    )
    plt.title("Effective Price vs. Customer Rating")
    plt.xlabel("Effective Price ($)")
    plt.ylabel("Rating")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "price_vs_rating.png", dpi=150)
    plt.close()


def generate_report(metrics: dict) -> None:
    """Write a structured Markdown analysis report."""
    report_path = OUTPUT_DIR / "analysis_report.md"
    lines = [
        "# Product Data Analysis Report\n",
        "## Key Metrics",
        f"- **Total Products Analyzed:** {metrics['total_products']}",
        f"- **Mean Effective Price:** ${metrics['mean_price']}",
        f"- **Median Effective Price:** ${metrics['median_price']}",
        f"- **Average Rating:** {metrics['avg_rating']} / 5.0",
        f"- **Total Inventory Value:** ${metrics['total_inventory_value']:,.2f}\n",
        "## Category Breakdown",
        metrics["category_stats"].to_markdown(),
        "\n## Top 5 Rated Products",
        metrics["top_rated"].to_markdown(index=False),
        "\n## Visualizations",
        "![Average Price by Category](avg_price_by_category.png)",
        "![Price vs Rating](price_vs_rating.png)",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("1. Fetching data from API...")
    raw_df = fetch_data(limit=100)

    print("2. Cleaning data...")
    clean_df = clean_data(raw_df)
    clean_df.to_csv(OUTPUT_DIR / "cleaned_products.csv", index=False)

    print("3. Running analysis...")
    metrics = analyze_data(clean_df)

    print("4. Generating plots & report...")
    generate_plots(clean_df, metrics["category_stats"])
    generate_report(metrics)

    print(f"Done! Check the '{OUTPUT_DIR}/' folder for results.")


if __name__ == "__main__":
    main()