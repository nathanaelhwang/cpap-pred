"""Train Somnoware classifiers for the frozen four day-8 CPAP trajectories.

Reuse the prior 15k trajectory partitions, nested XGBoost tuning, evaluation,
and serialization with questionnaire, sleep-study, age, sex, height, and weight
predictors. The ``use7_full`` variant adds seven first-week CPAP fields,
excluding the pressure-availability indicator.

Run in conda env ``myenv2``::

    python -m phase3_trajectory_analysis.train_questionnaire_sleep_trajectories --feature-set baseline
    python -m phase3_trajectory_analysis.train_questionnaire_sleep_trajectories --feature-set use7_full
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import phase3_trajectory_analysis.train_trajectory_classifier as trajectory
from phase2_adherence_prediction.questionnaire_sleep_features import SEVEN_DAY_CPAP_FEATURES, SOMNOWARE_RAW_FEATURES


def load_and_align_features(
    assignment: pd.DataFrame, feature_set: str
) -> tuple[pd.DataFrame, list[str], dict]:
    """Read selected predictors and verify their existing 15k row alignment."""
    if feature_set not in {"baseline", "use7_full"}:
        raise ValueError("Somnoware trajectories support only baseline or use7_full")

    feature_columns = list(SOMNOWARE_RAW_FEATURES)
    if feature_set == "use7_full":
        feature_columns.extend(SEVEN_DAY_CPAP_FEATURES)

    if feature_set == "baseline":
        feature_root = trajectory.V4 / "ins_15k"
        feature_files = {
            "main": feature_root / "X_15k_ins.parquet",
            "temp": feature_root / "X_15k_ins_temp.parquet",
        }
    else:
        feature_root = trajectory.EARLY_CPAP / "use7_full"
        feature_files = {
            "main": feature_root / "X_use7_full.parquet",
            "temp": feature_root / "X_use7_full_temp.parquet",
        }

    source_root = trajectory.V4 / "ins_74k"
    source_files = {
        "main": source_root / "X_74k_ins.parquet",
        "temp": source_root / "X_74k_ins_temp.parquet",
    }
    # Shared alignment fields are read locally for verification, then excluded
    # from the predictors unless they belong to the Somnoware feature schema.
    columns_to_read = list(dict.fromkeys([*feature_columns, *trajectory.ALIGN_COLUMNS]))
    frames: list[pd.DataFrame] = []
    fingerprints: dict[str, dict] = {}
    for split in ("main", "temp"):
        feature_path = feature_files[split]
        feature_file = pq.ParquetFile(feature_path)
        missing = set(columns_to_read) - set(feature_file.schema_arrow.names)
        if missing:
            raise ValueError(
                f"{feature_path.name} is missing requested columns: {sorted(missing)}"
            )

        split_rows = assignment.loc[assignment["split"].eq(split)]
        if feature_file.metadata.num_rows != len(split_rows):
            raise ValueError(
                f"{split}: assignment has {len(split_rows):,} rows but "
                f"{feature_path.name} has {feature_file.metadata.num_rows:,}"
            )

        features = pd.read_parquet(feature_path, columns=columns_to_read)
        source_check = pd.read_parquet(
            source_files[split], columns=list(trajectory.ALIGN_COLUMNS)
        )
        feature_index_column = (
            "feature_row_id" if "feature_row_id" in split_rows.columns else "row_id"
        )
        rows = split_rows.sort_values(feature_index_column).reset_index(drop=True)
        if feature_index_column == "feature_row_id":
            feature_indices = rows[feature_index_column].to_numpy(dtype="int64")
            if len(feature_indices) and feature_indices.max() >= len(features):
                raise ValueError(f"{split}: feature_row_id exceeds the feature table")
            features = features.iloc[feature_indices].reset_index(drop=True)
        else:
            features = features.reset_index(drop=True)

        row_indices = rows["row_id"].to_numpy(dtype="int64")
        if len(row_indices) and row_indices.max() >= len(source_check):
            raise ValueError(f"{split}: row_id exceeds the 74k alignment table")
        retained_source = source_check.iloc[row_indices].reset_index(drop=True)
        for column in trajectory.ALIGN_COLUMNS:
            left = retained_source[column].to_numpy(dtype="float64")
            right = features[column].to_numpy(dtype="float64")
            if not np.allclose(left, right, equal_nan=True):
                raise ValueError(
                    f"{split}: order-preserving 15k alignment failed at {column}"
                )

        selected = features.loc[:, feature_columns].copy()
        rows = rows.copy()
        rows["feature_row_id"] = np.arange(len(rows), dtype="int64")
        frames.append(pd.concat([rows, selected], axis=1))
        fingerprints[split] = {
            "path": str(feature_path),
            "sha256": trajectory.sha256_file(feature_path),
            "n_rows": len(selected),
            "selected_raw_feature_columns": feature_columns,
        }

    joined = pd.concat(frames, ignore_index=True)
    if len(joined) != len(assignment):
        raise ValueError("feature join changed the assignment row count")
    return joined, feature_columns, fingerprints


def main() -> None:
    """Supply Somnoware paths while retaining the original trainer's options."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--feature-set", choices=("baseline", "use7_full"), default="baseline"
    )
    options, _ = parser.parse_known_args()
    variant = "baseline" if options.feature_set == "baseline" else "7day_cpap"
    defaults = [
        "--assign",
        str(
            trajectory.REPO / "results" / "trajectory" / "post-7-cpap-usage"
            / "gbtm_assign_mean_hrs_night_ho20_w01_15k_k4.csv"
        ),
        "--tag", f"somnoware_15k_post7_k4_{options.feature_set}",
        "--analysis-dir",
        str(trajectory.REPO / "results" / "somnoware" / "trajectory" / variant),
        "--model-dir", str(trajectory.REPO / "models" / "somnoware"),
        "--device", "cpu",
        "--shap-importance",
    ]
    original_argv = sys.argv
    original_loader = trajectory.load_and_align_features
    sys.argv = [original_argv[0], *defaults, *original_argv[1:]]
    trajectory.load_and_align_features = load_and_align_features
    try:
        trajectory.main()
    finally:
        sys.argv = original_argv
        trajectory.load_and_align_features = original_loader


if __name__ == "__main__":
    main()
