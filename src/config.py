from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

MODEL_DATA_PATH = PROCESSED_DIR / "olist_model_data.csv"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
MLP_MODEL_PATH = ARTIFACTS_DIR / "mlp_model.joblib"
XGB_MODEL_PATH = ARTIFACTS_DIR / "xgb_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
SHAP_IMPORTANCE_PATH = ARTIFACTS_DIR / "shap_global_importance.csv"
SHAP_PLOT_PATH = ARTIFACTS_DIR / "shap_global_importance.png"

TARGET_COLUMN = "is_late"
TIME_COLUMN = "order_purchase_timestamp"

NUMERIC_FEATURES = [
    "purchase_year",
    "purchase_month",
    "purchase_day_of_week",
    "purchase_hour",
    "purchase_is_weekend",
    "estimated_delivery_days",
    "avg_shipping_deadline_days",
    "n_items",
    "n_distinct_products",
    "n_sellers",
    "total_price",
    "total_freight",
    "avg_item_price",
    "max_item_price",
    "total_product_weight_g",
    "avg_product_volume_cm3",
    "avg_photos_qty",
    "avg_description_length",
    "payment_value",
    "max_payment_installments",
    "n_payment_methods",
]

CATEGORICAL_FEATURES = [
    "customer_state",
    "seller_state",
    "product_category",
    "payment_type",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

BRAZIL_STATES = [
    "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA",
    "MT", "MS", "MG", "PA", "PB", "PR", "PE", "PI", "RJ", "RN",
    "RS", "RO", "RR", "SC", "SP", "SE", "TO",
]
