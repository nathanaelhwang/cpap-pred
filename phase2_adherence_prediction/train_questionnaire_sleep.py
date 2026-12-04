"""Train the four Somnoware binary outcomes with the existing v4 XGBoost engine.

Run in conda myenv2, once per feature set::

    python -m phase2_adherence_prediction.train_questionnaire_sleep --feature-set baseline
    python -m phase2_adherence_prediction.train_questionnaire_sleep --feature-set use7_full

The base engine supplies nested 5x5 CV, 40 Optuna trials per outer fold,
seed-42 stratified 80/20 splitting, temporal evaluation, 2,000 bootstrap
resamples, and held-out SHAP. --smoke, --models, and --resume pass through.
Both variants include age, sex (GENDER), height (HT), and weight (WT) in
addition to the questionnaire and index sleep-study predictors.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

import phase2_adherence_prediction.xgboost_pipeline as ro
from phase2_adherence_prediction.questionnaire_sleep_features import SOMNOWARE_RAW_FEATURES, SEVEN_DAY_CPAP_FEATURES


EXPECTED_ROWS = {"": 14_906, "_temp": 1_676}
FEATURE_SET = "baseline"


def configure(feature_set: str) -> None:
    """Select one feature family and isolate all of its artifacts."""
    global FEATURE_SET
    if feature_set not in {"baseline", "use7_full"}:
        raise ValueError("feature_set must be baseline or use7_full")
    FEATURE_SET = feature_set
    use7 = feature_set == "use7_full"
    family = "use7_full" if use7 else "15k"
    ro.DATA_ROOT = Path(
        str(Path(__file__).resolve().parents[1] / "data/final_v4_earlycpap") if use7
        else str(Path(__file__).resolve().parents[1] / "data/final_v4")
    )
    ro.FAMILIES = {family: "use7_full" if use7 else "ins_15k"}
    ro.X_TEMPLATE = "X_{tag}{suffix}.parquet" if use7 else "X_{tag}_ins{suffix}.parquet"
    ro.Y_TEMPLATE = (
        "y_{tag}_{okey}{suffix}.parquet" if use7
        else "y_{tag}_ins_{okey}{suffix}.parquet"
    )
    result_root = ro.PROJ_ROOT / "results" / "somnoware" / (
        "7day_cpap" if use7 else "baseline"
    )
    ro.MODELS_DIR = ro.PROJ_ROOT / "models" / "somnoware"
    ro.PROBA_DIR = result_root / "predicted_proba"
    ro.PERF_DIR = result_root / "performance"
    ro.SHAP_DIR = result_root / "shap"
    ro.IMG_DIR = result_root / "figures"
    ro.LOG_DIR = result_root / "logs"
    ro.SUMMARY_NAME = "performance_summary.csv"
    ro.DEVICE = "cpu"
    prefix = "somnoware_15k_use7_cpap" if use7 else "somnoware_15k"
    ro.MODELS = [
        (f"{prefix}_{key}", family, key, label) for key, label in ro.OUTCOMES
    ]
    ro.SMOKE_MODEL = f"{prefix}_cms"
    ro.load_and_encode = load_and_encode


def requested_features() -> list[str]:
    """Return the positive allowlist; CPAP fields enter only the use7 model."""
    features = list(SOMNOWARE_RAW_FEATURES)
    if FEATURE_SET == "use7_full":
        features.extend(SEVEN_DAY_CPAP_FEATURES)
    return features


def load_and_encode(family: str) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Validate cohort sizes and load only the permitted predictor columns."""
    folder = ro.DATA_ROOT / ro.FAMILIES[family]
    features = requested_features()
    frames = []
    for suffix, expected_n in EXPECTED_ROWS.items():
        path = folder / ro.X_TEMPLATE.format(tag=family, suffix=suffix)
        source = pq.ParquetFile(path)
        if source.metadata.num_rows != expected_n:
            raise ValueError(f"{path.name}: unexpected final-v4 15k cohort size")
        missing = set(features) - set(source.schema_arrow.names)
        if missing:
            raise ValueError(f"missing Somnoware predictors: {sorted(missing)}")
        for key, label in ro.OUTCOMES:
            y_path = folder / ro.Y_TEMPLATE.format(tag=family, okey=key, suffix=suffix)
            outcome = pq.ParquetFile(y_path)
            if outcome.metadata.num_rows != expected_n:
                raise ValueError(f"{y_path.name}: outcome/feature row count mismatch")
            if outcome.schema_arrow.names[0] != label:
                raise ValueError(f"{y_path.name}: unexpected outcome column")
        # Ignore pandas index metadata so identifiers cannot become an index.
        frame = source.read(columns=features).to_pandas(ignore_metadata=True)
        frames.append(ro.clean_numeric(frame[features], family, suffix))

    categories = ro.build_onehot_categories(*frames)
    encoded = [ro.encode_features(frame, categories) for frame in frames]
    if list(encoded[0].columns) != list(encoded[1].columns):
        raise ValueError("standard/temporal encoded columns do not match")
    schema = {
        "model_set": "somnoware",
        "feature_set": FEATURE_SET,
        "raw_feature_columns": features,
        "encoded_feature_columns": list(encoded[0].columns),
        "onehot_categories": categories,
        "study_type_mapping": ro.STUDY_MAP,
        "gender_mapping": ro.GENDER_MAP,
        "gender_unknown_handling": "NaN",
        "missing_values": "native XGBoost; inf and invalid negative ODI become NaN",
        "category_schema": "standard and temporal union, matching binary v4 engine",
        "cohort_rows": EXPECTED_ROWS,
        "cpap_anchor": "first positive-use night; calendar days 1-7" if FEATURE_SET == "use7_full" else None,
    }
    ro.PERF_DIR.mkdir(parents=True, exist_ok=True)
    (ro.PERF_DIR / f"{ro.art('preprocessing_schema')}.json").write_text(
        json.dumps(schema, indent=2), encoding="utf-8"
    )
    ro.log.info("Somnoware %s: %d raw -> %d encoded features", FEATURE_SET,
                len(features), encoded[0].shape[1])
    return encoded[0], encoded[1], folder


def annotate_cms_overlap() -> None:
    """Retain the existing flag for CMS's partial overlap with days 1-7."""
    path = ro.PERF_DIR / ro.SUMMARY_NAME
    if path.exists():
        performance = pd.read_csv(path)
        performance["flag_cms_overlap"] = [
            "partial" if FEATURE_SET == "use7_full" and outcome == "cms" else "none"
            for outcome in performance["outcome"]
        ]
        performance.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--feature-set", choices=("baseline", "use7_full"), default="baseline")
    args, remaining = parser.parse_known_args()
    configure(args.feature_set)
    sys.argv = [sys.argv[0], *remaining]
    try:
        ro.main()
    finally:
        annotate_cms_overlap()
    progress_name = "progress_smoke.json" if "--smoke" in remaining else "progress.json"
    progress = json.loads((ro.PERF_DIR / progress_name).read_text())
    if any(result.get("status") == "error" or result.get("shap_ok") is False
           for result in progress["models"].values()):
        raise SystemExit("Somnoware run has incomplete models or SHAP outputs; inspect progress")


if __name__ == "__main__":
    main()
