"""Build one modelling row per delivered Olist order.

Target: is_late = 1 when actual customer delivery is after the estimated date.
Only information plausibly available at checkout/order creation is used as a feature.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    MODEL_DATA_PATH,
    PROCESSED_DIR,
    RAW_DIR,
    TARGET_COLUMN,
    TIME_COLUMN,
)


REQUIRED_FILES = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_order_payments_dataset.csv",
]


def read_csv_required(filename: str) -> pd.DataFrame:
    path = RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {path}\n"
            "Letakkan CSV Olist di folder data/raw/. Lihat README.md untuk daftar file."
        )
    return pd.read_csv(path, low_memory=False)


def mode_or_unknown(values: pd.Series) -> str:
    """Return the most frequent non-null value, or Unknown."""
    mode = values.dropna().mode()
    return str(mode.iloc[0]) if not mode.empty else "Unknown"


def build_item_features() -> pd.DataFrame:
    items = read_csv_required("olist_order_items_dataset.csv")
    products = read_csv_required("olist_products_dataset.csv")
    sellers = read_csv_required("olist_sellers_dataset.csv")

    product_columns = [
        "product_id",
        "product_category_name",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
        "product_photos_qty",
        "product_description_lenght",
    ]
    product_columns = [c for c in product_columns if c in products.columns]
    items = items.merge(products[product_columns], on="product_id", how="left")
    items = items.merge(
        sellers[[c for c in ["seller_id", "seller_state"] if c in sellers.columns]],
        on="seller_id",
        how="left",
    )

    # Volume is only a derived product attribute; missing dimensions stay missing.
    dimension_cols = ["product_length_cm", "product_height_cm", "product_width_cm"]
    if all(c in items.columns for c in dimension_cols):
        items["product_volume_cm3"] = (
            items["product_length_cm"]
            * items["product_height_cm"]
            * items["product_width_cm"]
        )
    else:
        items["product_volume_cm3"] = np.nan

    items["shipping_limit_date"] = pd.to_datetime(
        items.get("shipping_limit_date"), errors="coerce"
    )

    aggregation = {
        "n_items": ("order_item_id", "count"),
        "n_distinct_products": ("product_id", "nunique"),
        "n_sellers": ("seller_id", "nunique"),
        "total_price": ("price", "sum"),
        "total_freight": ("freight_value", "sum"),
        "avg_item_price": ("price", "mean"),
        "max_item_price": ("price", "max"),
        "total_product_weight_g": ("product_weight_g", "sum"),
        "avg_product_volume_cm3": ("product_volume_cm3", "mean"),
        "avg_photos_qty": ("product_photos_qty", "mean"),
        "avg_description_length": ("product_description_lenght", "mean"),
        "seller_state": ("seller_state", mode_or_unknown),
        "product_category": ("product_category_name", mode_or_unknown),
        "shipping_limit_date": ("shipping_limit_date", "mean"),
    }
    # Keep only aggregations whose source columns actually exist.
    aggregation = {
        name: spec for name, spec in aggregation.items() if spec[0] in items.columns
    }
    result = items.groupby("order_id", as_index=False).agg(**aggregation)
    return result


def build_payment_features() -> pd.DataFrame:
    payments = read_csv_required("olist_order_payments_dataset.csv")
    result = payments.groupby("order_id", as_index=False).agg(
        payment_value=("payment_value", "sum"),
        max_payment_installments=("payment_installments", "max"),
        n_payment_methods=("payment_type", "nunique"),
        payment_type=("payment_type", mode_or_unknown),
    )
    return result


def main() -> None:
    print("[1/5] Membaca tabel orders dan pelanggan...")
    orders = read_csv_required("olist_orders_dataset.csv")
    customers = read_csv_required("olist_customers_dataset.csv")

    date_columns = [
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for column in date_columns:
        orders[column] = pd.to_datetime(orders[column], errors="coerce")

    # Label hanya bisa dihitung untuk pesanan selesai yang memiliki dua tanggal.
    orders = orders[
        (orders["order_status"] == "delivered")
        & orders["order_delivered_customer_date"].notna()
        & orders["order_estimated_delivery_date"].notna()
        & orders["order_purchase_timestamp"].notna()
    ].copy()
    orders[TARGET_COLUMN] = (
        orders["order_delivered_customer_date"]
        > orders["order_estimated_delivery_date"]
    ).astype("int8")

    # Waktu pembelian dan estimasi tenggat diketahui ketika pesanan dibuat.
    purchase = orders["order_purchase_timestamp"]
    orders["purchase_year"] = purchase.dt.year
    orders["purchase_month"] = purchase.dt.month
    orders["purchase_day_of_week"] = purchase.dt.dayofweek
    orders["purchase_hour"] = purchase.dt.hour
    orders["purchase_is_weekend"] = purchase.dt.dayofweek.isin([5, 6]).astype(int)
    orders["estimated_delivery_days"] = (
        orders["order_estimated_delivery_date"] - purchase
    ).dt.total_seconds() / 86400

    customer_cols = ["customer_id", "customer_state"]
    merged = orders.merge(customers[customer_cols], on="customer_id", how="left")

    print("[2/5] Menggabungkan ringkasan barang, produk, dan penjual...")
    item_features = build_item_features()
    merged = merged.merge(item_features, on="order_id", how="left")
    merged["avg_shipping_deadline_days"] = (
        pd.to_datetime(merged["shipping_limit_date"], errors="coerce")
        - merged[TIME_COLUMN]
    ).dt.total_seconds() / 86400
    merged.drop(columns=["shipping_limit_date"], inplace=True, errors="ignore")

    print("[3/5] Menggabungkan informasi pembayaran...")
    payment_features = build_payment_features()
    merged = merged.merge(payment_features, on="order_id", how="left")

    # Translation file hanya mengubah nama kategori; kategorinya sendiri tetap dapat dipakai.
    translation_path = RAW_DIR / "product_category_name_translation.csv"
    if translation_path.exists():
        translation = pd.read_csv(translation_path)
        if {"product_category_name", "product_category_name_english"}.issubset(
            translation.columns
        ):
            translation_map = dict(
                zip(
                    translation["product_category_name"],
                    translation["product_category_name_english"],
                )
            )
            merged["product_category"] = merged["product_category"].map(
                lambda x: translation_map.get(x, x) if pd.notna(x) else x
            )

    # Missing values are left for the sklearn imputer; categorical missing values use Unknown.
    for col in CATEGORICAL_FEATURES:
        if col not in merged.columns:
            merged[col] = "Unknown"
        merged[col] = merged[col].fillna("Unknown").astype(str)

    for col in FEATURES:
        if col not in merged.columns:
            merged[col] = np.nan
        if col not in CATEGORICAL_FEATURES:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")

    output_columns = ["order_id", TIME_COLUMN, TARGET_COLUMN] + FEATURES
    modelling_data = merged[output_columns].copy()
    modelling_data = modelling_data.replace([np.inf, -np.inf], np.nan)
    modelling_data = modelling_data.dropna(subset=[TARGET_COLUMN, TIME_COLUMN])
    modelling_data[TARGET_COLUMN] = modelling_data[TARGET_COLUMN].astype(int)
    modelling_data = modelling_data.sort_values(TIME_COLUMN).reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    modelling_data.to_csv(MODEL_DATA_PATH, index=False)

    late_rate = modelling_data[TARGET_COLUMN].mean() * 100
    print("[4/5] Dataset modelling berhasil dibuat.")
    print(f"Jumlah pesanan valid : {len(modelling_data):,}")
    print(f"Jumlah fitur         : {len(FEATURES)}")
    print(f"Persentase terlambat : {late_rate:.2f}%")
    print(f"File tersimpan       : {MODEL_DATA_PATH}")
    print("[5/5] Selesai. Jalankan: python -m src.train")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Gagal menyiapkan data: {exc}", file=sys.stderr)
        raise
