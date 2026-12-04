"""Train parsimonious-baseline + first-use-day-1--7 CPAP XGBoost models.

This feature-restricted wrapper uses the final-v4 ``use7_full`` cohort but
loads only the nine UPenn parsimonious baseline predictors and the established
seven CPAP features. It preserves ``xgboost_pipeline.py``'s nested 5x5 CV,
40-trial Optuna tuning, 80/20 holdout, temporal evaluation, bootstrap AUC CIs,
and held-out SHAP workflow.

Run under the ``myenv2`` conda environment::

    conda run -n myenv2 python -m phase2_adherence_prediction.train_parsimonious_combined
    conda run -n myenv2 python -m phase2_adherence_prediction.train_parsimonious_combined --resume

Trained models are written to ``models/upenn_parsimonious/7day_cpap``.
"""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

import phase2_adherence_prediction.xgboost_pipeline as ro
from phase2_adherence_prediction.parsimonious_features import (
    SEVEN_DAY_CPAP_FEATURES,
    UPENN_PARSIMONIOUS_RAW_FEATURES,
)


# ``use7`` is anchored at the first night with positive CPAP use. The stored
# row counts tie this wrapper to the same final-v4 15k and temporal cohorts.
ro.DATA_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4_earlycpap")
ro.FAMILIES = {"use7_full": "use7_full"}
ro.X_TEMPLATE = "X_{tag}{suffix}.parquet"
ro.Y_TEMPLATE = "y_{tag}_{okey}{suffix}.parquet"
EXPECTED_STANDARD_N = 14_906
EXPECTED_TEMPORAL_N = 1_676

# Isolate this model family from the existing baseline-only artifacts.
RESULT_ROOT = (
    ro.PROJ_ROOT / "results" / "tree-based" / "upenn_parsimonious" / "7day_cpap"
)
ro.MODELS_DIR = ro.PROJ_ROOT / "models" / "upenn_parsimonious" / "7day_cpap"
ro.PROBA_DIR = RESULT_ROOT / "predicted_proba"
ro.PERF_DIR = RESULT_ROOT / "performance"
ro.SHAP_DIR = RESULT_ROOT / "shap"
ro.IMG_DIR = ro.PROJ_ROOT / "images" / "shap" / "upenn_parsimonious" / "7day_cpap"
ro.SUMMARY_NAME = "performance_summary_upenn_parsimonious_use7_cpap.csv"
ro.DEVICE = "cpu"

ro.MODELS = [
    (
        f"upenn_parsimonious_15k_use7_cpap_{outcome_key}",
        "use7_full",
        outcome_key,
        y_column,
    )
    for outcome_key, y_column in ro.OUTCOMES
]
ro.SMOKE_MODEL = "upenn_parsimonious_15k_use7_cpap_cms"

FEATURES = list(UPENN_PARSIMONIOUS_RAW_FEATURES + SEVEN_DAY_CPAP_FEATURES)


def _validate_outcome_rows(folder: Path) -> None:
    """Ensure every outcome remains row-aligned with both feature cohorts."""
    for outcome_key, _ in ro.OUTCOMES:
        for suffix, expected_n in (
            ("", EXPECTED_STANDARD_N),
            ("_temp", EXPECTED_TEMPORAL_N),
        ):
            path = folder / ro.Y_TEMPLATE.format(
                tag="use7_full", okey=outcome_key, suffix=suffix
            )
            actual_n = pq.ParquetFile(path).metadata.num_rows
            if actual_n != expected_n:
                raise SystemExit(
                    f"unexpected {path.name} row count: "
                    f"{actual_n:,} (expected {expected_n:,})"
                )


def load_and_encode(family: str) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Load only the requested baseline and seven-day CPAP predictors."""
    folder = ro.DATA_ROOT / ro.FAMILIES[family]
    standard_path = folder / ro.X_TEMPLATE.format(tag=family, suffix="")
    temporal_path = folder / ro.X_TEMPLATE.format(tag=family, suffix="_temp")
    standard_file = pq.ParquetFile(standard_path)
    temporal_file = pq.ParquetFile(temporal_path)

    standard_n = standard_file.metadata.num_rows
    temporal_n = temporal_file.metadata.num_rows
    if standard_n != EXPECTED_STANDARD_N or temporal_n != EXPECTED_TEMPORAL_N:
        raise SystemExit(
            "unexpected final-v4 use7_full cohort size: "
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
    _validate_outcome_rows(folder)

    # Read only the requested columns. The source's other baseline fields are
    # deliberately excluded from this parsimonious model family.
    X = pd.read_parquet(standard_path, columns=FEATURES).reset_index(drop=True)
    X_temp = pd.read_parquet(temporal_path, columns=FEATURES).reset_index(drop=True)
    X = ro.clean_numeric(X, family, "")
    X_temp = ro.clean_numeric(X_temp, family, "_temp")
    categories = ro.build_onehot_categories(X, X_temp)
    X_encoded = ro.encode_features(X, categories)
    X_temp_encoded = ro.encode_features(X_temp, categories)

    if list(X_encoded.columns) != list(X_temp_encoded.columns):
        raise AssertionError("encoded standard and temporal columns are misaligned")

    ro.log.info(
        "UPenn parsimonious + 7-day CPAP %s: %d raw features -> "
        "%d encoded features: %s",
        family,
        len(FEATURES),
        X_encoded.shape[1],
        list(X_encoded.columns),
    )
    return X_encoded, X_temp_encoded, folder


def annotate_cms_overlap() -> None:
    """Mark CMS rows because its days-1--90 definition includes days 1--7."""
    path = ro.PERF_DIR / ro.SUMMARY_NAME
    if not path.exists():
        return
    performance = pd.read_csv(path)
    performance["flag_cms_overlap"] = performance["outcome"].map(
        lambda outcome: "partial" if outcome == "cms" else "none"
    )
    performance.to_csv(path, index=False)
    ro.log.info("annotated CMS predictor/outcome overlap in %s", path.name)


ro.load_and_encode = load_and_encode


if __name__ == "__main__":
    try:
        ro.main()
    finally:
        annotate_cms_overlap()
