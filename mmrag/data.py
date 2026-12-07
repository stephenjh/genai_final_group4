"""Stage 1: download the Amazon Product Dataset 2020 and turn it into clean product records.

Run:  python -m mmrag.data
Writes data/processed/products.parquet and reports/data_report.md.
"""

from __future__ import annotations

import html
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd

from mmrag import config

PLACEHOLDER_IMAGE_MARKERS = ("transparent-pixel",)
ABOUT_BOILERPLATE = {"make sure this fits by entering your model number."}
TECH_BOILERPLATE_PREFIXES = ("go to your orders",)
# Both phrases also appear mid-text and with spaces squashed out ("(Viewshippingratesandpolicies)").
REVIEWS_RE = re.compile(r"show\s*up\s*to\s*2\s*reviews\s*by\s*default", re.IGNORECASE)
SHIPPING_NOTE_RE = re.compile(r"\(\s*view\s*shipping\s*rates\s*and\s*policies\s*\)", re.IGNORECASE)

# Spec keys arrive with inconsistent spacing ("Item model number" vs "Itemmodelnumber"),
# so they are matched on a squashed lowercase form.
SPEC_KEYS = {
    "asin": "ASIN",
    "itemmodelnumber": "Model number",
    "productdimensions": "Product dimensions",
    "itemweight": "Item weight",
    "shippingweight": "Shipping weight",
    "manufacturerrecommendedage": "Recommended age",
    "manufacturer": "Manufacturer",
    "batteries": "Batteries",
    "department": "Department",
    "datefirstavailable": "Date first available",
    "datefirstlistedonamazon": "Date first available",
}

PRICE_RE = re.compile(r"\$\s*([\d,]+(?:\s*\.\s*\d{1,2})?)")


def download_raw() -> Path:
    """Fetch the Kaggle CSV (public, no credentials needed) into data/raw/."""
    import kagglehub

    target = config.RAW_DIR / config.RAW_CSV_NAME
    if target.exists():
        return target
    cache_dir = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
    matches = list(cache_dir.rglob(config.RAW_CSV_NAME))
    if not matches:
        raise FileNotFoundError(f"{config.RAW_CSV_NAME} not found under {cache_dir}")
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(matches[0], target)
    return target


def normalize_text(value) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


def parse_price(value) -> float | None:
    """Lowest dollar amount in the field ('$8.25 - $31.95' -> 8.25, '$14.99 $ 14 . 99' -> 14.99)."""
    if not isinstance(value, str):
        return None
    amounts = [float(re.sub(r"[\s,]", "", m)) for m in PRICE_RE.findall(value)]
    return min(amounts) if amounts else None


def split_category(value) -> list[str]:
    return [part.strip() for part in normalize_text(value).split("|") if part.strip()]


def parse_features(value) -> list[str]:
    parts = [normalize_text(p) for p in str(value).split("|")] if isinstance(value, str) else []
    return [p for p in parts if p and p.lower() not in ABOUT_BOILERPLATE]


def parse_description(value) -> str:
    """Technical Details is mostly return-policy and shipping boilerplate wrapped around a description."""
    if not isinstance(value, str):
        return ""
    kept = []
    for part in value.split("|"):
        part = normalize_text(REVIEWS_RE.sub(" ", part))
        # segments carrying the shipping note are bare weight lines ("13.4 ounces (View shipping ...)")
        if not part or part.lower().startswith(TECH_BOILERPLATE_PREFIXES) or SHIPPING_NOTE_RE.search(part):
            continue
        kept.append(part)
    return " ".join(kept)


def parse_specs(value) -> dict[str, str]:
    specs: dict[str, str] = {}
    if not isinstance(value, str):
        return specs
    for part in value.split("|"):
        key, sep, val = part.partition(":")
        if not sep:
            continue
        label = SPEC_KEYS.get(re.sub(r"\s+", "", key).lower())
        val = normalize_text(SHIPPING_NOTE_RE.sub("", val))
        if label and val and label not in specs:
            specs[label] = val
    return specs


def split_images(value) -> list[str]:
    urls = [u.strip() for u in str(value).split("|")] if isinstance(value, str) else []
    seen, out = set(), []
    for url in urls:
        if url and url not in seen and not any(m in url for m in PLACEHOLDER_IMAGE_MARKERS):
            seen.add(url)
            out.append(url)
    return out


def build_doc_text(rec: dict) -> str:
    """Full product description handed to the LLM as retrieved context."""
    lines = [f"Product: {rec['name']}"]
    if rec["category_path"]:
        lines.append(f"Category: {' > '.join(rec['category_path'])}")
    if rec["price"] is not None:
        lines.append(f"Price: ${rec['price']:.2f}")
    if rec["model_number"]:
        lines.append(f"Model number: {rec['model_number']}")
    if rec["features"]:
        lines.append("Features:")
        lines.extend(f"- {f}" for f in rec["features"])
    if rec["description"]:
        lines.append(f"Description: {rec['description']}")
    specs = {k: v for k, v in rec["specs"].items() if k not in ("ASIN", "Model number")}
    if specs:
        lines.append("Specifications: " + "; ".join(f"{k}: {v}" for k, v in specs.items()))
    return "\n".join(lines)


# CLIP's text encoder truncates at 77 tokens, so each variant leads with the most identifying fields.
# The retrieval eval (mmrag.evaluate) compares these to pick the attribute combination we index.
CLIP_TEXT_VARIANTS = {
    "title": lambda r: r["name"],
    "title_category": lambda r: f"{r['name']}. Category: {r['leaf_category']}" if r["leaf_category"] else r["name"],
    "title_category_features": lambda r: ". ".join(
        x for x in (r["name"], r["leaf_category"], " ".join(r["features"])) if x
    ),
    "title_description": lambda r: ". ".join(x for x in (r["name"], r["description"]) if x),
}
DEFAULT_CLIP_TEXT_VARIANT = "title_category"


def build_products(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw rows into product records; returns (products, stats for the data report)."""
    stats = {"raw_rows": len(raw), "raw_columns": raw.shape[1]}
    stats["empty_columns"] = [c for c in raw.columns if raw[c].isna().all()]
    stats["column_fill_rate"] = raw.notna().mean().round(3).to_dict()

    records = []
    for row in raw.to_dict("records"):
        category_path = split_category(row["Category"])
        specs = parse_specs(row["Product Specification"])
        model_number = normalize_text(row["Model Number"]) or specs.get("Model number", "")
        rec = {
            "product_id": row["Uniq Id"],
            "name": normalize_text(row["Product Name"]),
            "category_path": category_path,
            "main_category": category_path[0] if category_path else "",
            "leaf_category": category_path[-1] if category_path else "",
            "price": parse_price(row["Selling Price"]),
            "model_number": model_number,
            "features": parse_features(row["About Product"]),
            "description": parse_description(row["Technical Details"]),
            "specs": specs,
            "image_urls": split_images(row["Image"]),
            "product_url": normalize_text(row["Product Url"]),
        }
        records.append(rec)

    # Drop images shared across many products: they are store banners or "no image" tiles,
    # and they make image-based ground truth ambiguous.
    usage = Counter(u for rec in records for u in rec["image_urls"])
    shared = {u for u, n in usage.items() if n > config.MAX_PRODUCTS_PER_IMAGE}
    stats["shared_images_removed"] = len(shared)
    for rec in records:
        rec["image_urls"] = [u for u in rec["image_urls"] if u not in shared]

    df = pd.DataFrame(records)
    stats["rows_without_valid_image"] = int((df["image_urls"].str.len() == 0).sum())
    df = df[df["image_urls"].str.len() > 0]
    # A name with no real word (the raw data has a product called "-") embeds to a generic vector
    # that CLIP ranks near the top for almost any query.
    has_name = df["name"].str.contains(r"[A-Za-z]{2}")
    stats["rows_without_usable_name"] = int((~has_name).sum())
    df = df[has_name]

    df["doc_text"] = [build_doc_text(r) for r in df.to_dict("records")]
    stats["duplicate_names_removed"] = int(df["name"].duplicated().sum())
    df = (
        df.assign(_len=df["doc_text"].str.len())
        .sort_values("_len", ascending=False)
        .drop_duplicates("name")
        .drop(columns="_len")
        .sort_values("product_id")
        .reset_index(drop=True)
    )
    df["clip_text"] = [CLIP_TEXT_VARIANTS[DEFAULT_CLIP_TEXT_VARIANT](r) for r in df.to_dict("records")]
    df["specs"] = df["specs"].map(json.dumps)  # parquet-friendly
    stats["final_products"] = len(df)
    return df, stats


def write_report(df: pd.DataFrame, stats: dict, path: Path) -> None:
    fill = stats["column_fill_rate"]
    n_img = df["image_urls"].str.len()
    lines = [
        "# Data report: Amazon Product Dataset 2020",
        "",
        "Generated by `python -m mmrag.data`.",
        "",
        "## Pipeline counts",
        "",
        f"- Raw rows: {stats['raw_rows']:,} ({stats['raw_columns']} columns)",
        f"- Columns that are 100% empty and dropped: {len(stats['empty_columns'])} "
        f"({', '.join(stats['empty_columns'])})",
        f"- Shared banner/placeholder image URLs removed (used by >{config.MAX_PRODUCTS_PER_IMAGE} products): "
        f"{stats['shared_images_removed']:,}",
        f"- Rows dropped for having no usable product image: {stats['rows_without_valid_image']:,}",
        f"- Rows dropped for having no usable product name: {stats['rows_without_usable_name']:,}",
        f"- Duplicate product names removed (kept the most complete row): {stats['duplicate_names_removed']:,}",
        f"- **Final products: {stats['final_products']:,}**",
        "",
        "## Raw column fill rate",
        "",
        "| Column | Non-null |",
        "|---|---|",
        *[f"| {c} | {v:.1%} |" for c, v in sorted(fill.items(), key=lambda kv: -kv[1])],
        "",
        "## Cleaned field coverage",
        "",
        f"- Category path: {(df['category_path'].str.len() > 0).mean():.1%}",
        f"- Price parsed: {df['price'].notna().mean():.1%} (median ${df['price'].median():.2f})",
        f"- Model number: {(df['model_number'] != '').mean():.1%}",
        f"- Feature bullets: {(df['features'].str.len() > 0).mean():.1%}",
        f"- Description (from Technical Details): {(df['description'] != '').mean():.1%}",
        f"- Images per product: mean {n_img.mean():.2f}; products with >=2 images: {(n_img >= 2).mean():.1%}",
        f"- doc_text length (chars): median {df['doc_text'].str.len().median():.0f}, "
        f"max {df['doc_text'].str.len().max():,}",
        "",
        "## Top-level categories",
        "",
        "| Category | Products |",
        "|---|---|",
        *[f"| {c or '(none)'} | {n:,} |" for c, n in df["main_category"].value_counts().head(12).items()],
        "",
        "## Example cleaned record (`doc_text`)",
        "",
        "```",
        df["doc_text"].iloc[0][:1500],
        "```",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def load_products() -> pd.DataFrame:
    df = pd.read_parquet(config.PRODUCTS_PARQUET)
    df["specs"] = df["specs"].map(json.loads)
    for col in ("category_path", "features", "image_urls"):
        df[col] = df[col].map(list)
    return df


def main() -> None:
    raw_path = download_raw()
    df, stats = build_products(pd.read_csv(raw_path))
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.PRODUCTS_PARQUET, index=False)
    write_report(df, stats, config.REPORTS_DIR / "data_report.md")
    print(f"Wrote {len(df):,} products to {config.PRODUCTS_PARQUET}")
    print(f"Wrote report to {config.REPORTS_DIR / 'data_report.md'}")


if __name__ == "__main__":
    main()
