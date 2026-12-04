"""Train the UPenn parsimonious XGBoost models on the final-v4 15k cohort.

This is a feature-restricted wrapper around ``xgboost_pipeline.py``. It keeps the
established training and evaluation procedure (nested 5x5 CV with 40 Optuna
trials, a stratified 80/20 holdout, temporal evaluation, bootstrap AUC CIs, and
held-out SHAP) while selecting only the analyst-specified predictors.

Run under the ``myenv2`` conda environment::

    conda run -n myenv2 python -m phase2_adherence_prediction.train_parsimonious_baseline
    conda run -n myenv2 python -m phase2_adherence_prediction.train_parsimonious_baseline --resume

Trained models are written to ``models/upenn_parsimonious``.
"""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

import phase2_adherence_prediction.xgboost_pipeline as ro
from phase2_adherence_prediction.parsimonious_features import UPENN_PARSIMONIOUS_RAW_FEATURES


# Use the exact final-v4 questionnaire-complete cohort used by the other 15k
# models. The stored row counts are checked below so a different cohort cannot
# be substituted silently.
ro.DATA_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4")
ro.FAMILIES = {"15k": "ins_15k"}
EXPECTED_STANDARD_N = 14_906
EXPECTED_TEMPORAL_N = 1_676

# Keep all outputs for this model family isolated from existing analyses.
UPENN_RESULTS = ro.PROJ_ROOT / "results" / "tree-based" / "upenn_parsimonious"
ro.MODELS_DIR = ro.PROJ_ROOT / "models" / "upenn_parsimonious"
ro.PROBA_DIR = UPENN_RESULTS / "predicted_proba"
ro.PERF_DIR = UPENN_RESULTS / "performance"
ro.SHAP_DIR = UPENN_RESULTS / "shap"
ro.IMG_DIR = ro.PROJ_ROOT / "images" / "shap" / "upenn_parsimonious"
ro.SUMMARY_NAME = "performance_summary_upenn_parsimonious.csv"
# This low-dimensional design is substantially faster on CPU than on the GPU
# after transfer overhead (verified by the end-to-end smoke run).
ro.DEVICE = "cpu"

# Four outcomes on the single 15k cohort.
ro.MODELS = [
    (f"upenn_parsimonious_15k_{outcome_key}", "15k", outcome_key, y_column)
    for outcome_key, y_column in ro.OUTCOMES
]
ro.SMOKE_MODEL = "upenn_parsimonious_15k_cms"

# Raw source columns, in the order supplied by the analyst. ``RACE_ETH`` is
# expanded by the base encoder into every level observed in either cohort.
FEATURES = list(UPENN_PARSIMONIOUS_RAW_FEATURES)


def load_and_encode(family: str) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Load the 15k features, restrict them, clean, and encode categoricals."""
    folder = ro.DATA_ROOT / ro.FAMILIES[family]
    standard_path = folder / ro.X_TEMPLATE.format(tag=family, suffix="")
    temporal_path = folder / ro.X_TEMPLATE.format(tag=family, suffix="_temp")
    standard_file = pq.ParquetFile(standard_path)
    temporal_file = pq.ParquetFile(temporal_path)

    standard_n = standard_file.metadata.num_rows
    temporal_n = temporal_file.metadata.num_rows
    if standard_n != EXPECTED_STANDARD_N or temporal_n != EXPECTED_TEMPORAL_N:
        raise SystemExit(
            "unexpected final-v4 15k cohort size: "
            f"standard={standard_n:,} (expected {EXPECTED_STANDARD_N:,}), "
            f"temporal={temporal_n:,} (expected {EXPECTED_TEMPORAL_N:,})"
        )

    standard_columns = set(standard_file.schema_arrow.names)
    temporal_columns = set(temporal_file.schema_arrow.names)
    missing = [
        column
        for column in FEATURES
        if column not in standard_columns or column not in temporal_columns
    ]
    if missing:
        raise SystemExit(f"missing requested feature(s) in cohort {family}: {missing}")

    # Read only the requested predictor columns; the remaining cohort fields are
    # neither needed nor loaded by this model family.
    X = pd.read_parquet(standard_path, columns=FEATURES).reset_index(drop=True)
    X_temp = pd.read_parquet(temporal_path, columns=FEATURES).reset_index(drop=True)
    X = ro.clean_numeric(X[FEATURES].copy(), family, "")
    X_temp = ro.clean_numeric(X_temp[FEATURES].copy(), family, "_temp")
    categories = ro.build_onehot_categories(X, X_temp)
    X_encoded = ro.encode_features(X, categories)
    X_temp_encoded = ro.encode_features(X_temp, categories)

    if list(X_encoded.columns) != list(X_temp_encoded.columns):
        raise AssertionError("encoded standard and temporal columns are misaligned")

    ro.log.info(
        "UPenn parsimonious %s: %d raw features -> %d encoded features: %s",
        family,
        len(FEATURES),
        X_encoded.shape[1],
        list(X_encoded.columns),
    )
    return X_encoded, X_temp_encoded, folder


ro.load_and_encode = load_and_encode


if __name__ == "__main__":
    ro.main()
