"""Train and compare an MLP Feedforward Neural Network and XGBoost classifier."""

from __future__ import annotations

import json
import sys
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    FEATURES,
    METADATA_PATH,
    METRICS_PATH,
    MLP_MODEL_PATH,
    MODEL_DATA_PATH,
    NUMERIC_FEATURES,
    PREPROCESSOR_PATH,
    SHAP_IMPORTANCE_PATH,
    SHAP_PLOT_PATH,
    TARGET_COLUMN,
    TIME_COLUMN,
    XGB_MODEL_PATH,
)


RANDOM_STATE = 42
TEST_FRACTION = 0.20


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=5,
                    sparse_output=True,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def calculate_metrics(model, X_test, y_test) -> dict:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    try:
        auc = float(roc_auc_score(y_test, probabilities))
    except ValueError:
        auc = None
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Tepat waktu", "Terlambat"],
            output_dict=True,
            zero_division=0,
        ),
    }


def shap_values_for_positive_class(explainer, X_array: np.ndarray) -> np.ndarray:
    values = explainer.shap_values(X_array)
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        # Some SHAP/XGBoost combinations return (sample, feature, class).
        values = values[:, :, 1]
    return values


def make_global_shap_report(xgb_model, X_test_transformed, feature_names) -> None:
    """Create a global SHAP bar chart from a manageable sample of the test set."""
    sample_size = min(500, X_test_transformed.shape[0])
    if sample_size == 0:
        return
    rng = np.random.default_rng(RANDOM_STATE)
    indices = rng.choice(X_test_transformed.shape[0], size=sample_size, replace=False)
    sample = X_test_transformed[indices]
    if hasattr(sample, "toarray"):
        sample = sample.toarray()
    explainer = shap.TreeExplainer(xgb_model)
    values = shap_values_for_positive_class(explainer, np.asarray(sample))
    mean_abs = np.abs(values).mean(axis=0)
    importance = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs}
    ).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(SHAP_IMPORTANCE_PATH, index=False)

    top = importance.head(15).sort_values("mean_abs_shap", ascending=True)
    plt.figure(figsize=(10, 7))
    plt.barh(top["feature"], top["mean_abs_shap"])
    plt.xlabel("Rata-rata nilai absolut SHAP")
    plt.ylabel("Fitur")
    plt.title("Global Feature Importance — XGBoost + SHAP")
    plt.tight_layout()
    plt.savefig(SHAP_PLOT_PATH, dpi=160, bbox_inches="tight")
    plt.close()


def main() -> None:
    if not MODEL_DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset hasil preprocessing belum ada. Jalankan terlebih dahulu: "
            "python -m src.prepare_data"
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/7] Memuat dataset...")
    data = pd.read_csv(MODEL_DATA_PATH, low_memory=False)
    data[TIME_COLUMN] = pd.to_datetime(data[TIME_COLUMN], errors="coerce")
    data = data.dropna(subset=[TIME_COLUMN, TARGET_COLUMN]).sort_values(TIME_COLUMN)

    X = data[FEATURES].copy()
    y = data[TARGET_COLUMN].astype(int).copy()
    if y.nunique() < 2:
        raise ValueError("Target hanya memiliki satu kelas. Periksa definisi label.")

    # Chronological split: test set contains the latest 20% of orders.
    split_index = int(len(data) * (1 - TEST_FRACTION))
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        warnings.warn(
            "Salah satu bagian split hanya memiliki satu kelas. Metrik ROC-AUC mungkin tidak tersedia."
        )

    print(f"Data latih : {len(X_train):,} baris")
    print(f"Data uji   : {len(X_test):,} baris (periode paling baru)")
    print("[2/7] Melakukan preprocessing...")
    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    feature_names = preprocessor.get_feature_names_out().tolist()

    print("[3/7] Melatih Feedforward Neural Network (MLP)...")
    mlp_model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=0.001,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=10,
        random_state=RANDOM_STATE,
        verbose=False,
    )
    # Balanced sample weights make late orders (usually the minority class) matter during fitting.
    mlp_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    mlp_model.fit(X_train_t, y_train, sample_weight=mlp_weights)
    joblib.dump(mlp_model, MLP_MODEL_PATH)

    print("[4/7] Melatih XGBoost...")
    positive = max(int((y_train == 1).sum()), 1)
    negative = int((y_train == 0).sum())
    xgb_model = XGBClassifier(
        n_estimators=350,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        scale_pos_weight=negative / positive,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_model.fit(X_train_t, y_train)
    joblib.dump(xgb_model, XGB_MODEL_PATH)

    print("[5/7] Mengevaluasi kedua model...")
    metrics = {
        "MLP": calculate_metrics(mlp_model, X_test_t, y_test),
        "XGBoost": calculate_metrics(xgb_model, X_test_t, y_test),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    print("\n=== PERBANDINGAN MODEL (TEST SET) ===")
    comparison = pd.DataFrame(
        {
            model_name: {
                metric: values[metric]
                for metric in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
            }
            for model_name, values in metrics.items()
        }
    ).T
    print(comparison.round(4).to_string())

    print("\n[6/7] Menghitung SHAP untuk XGBoost...")
    make_global_shap_report(xgb_model, X_test_t, feature_names)

    category_options = {}
    for column in CATEGORICAL_FEATURES:
        values = data[column].fillna("Unknown").astype(str).value_counts().head(40).index
        category_options[column] = [str(value) for value in values]

    metadata = {
        "dataset_rows": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "late_rate_percent": float(y.mean() * 100),
        "test_period_start": str(data.iloc[split_index][TIME_COLUMN].date()),
        "test_period_end": str(data.iloc[-1][TIME_COLUMN].date()),
        "feature_count_after_encoding": int(len(feature_names)),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "features": FEATURES,
        "category_options": category_options,
        "default_threshold": 0.5,
        "target_definition": "1 jika tanggal aktual diterima pelanggan melewati tanggal estimasi; 0 jika tidak.",
        "split_method": "Chronological 80:20; 20% pesanan dengan tanggal pembelian terbaru menjadi test set.",
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    print("[7/7] Selesai.")
    print(f"Model dan hasil evaluasi tersimpan di: {ARTIFACTS_DIR}")
    print("Jalankan aplikasi dengan: streamlit run app.py")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Proses training gagal: {exc}", file=sys.stderr)
        raise
