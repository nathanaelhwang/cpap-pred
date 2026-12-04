"""Train day-8 trajectory classifiers with UPenn parsimonious baselines.

This wrapper reuses ``train_trajectory_classifier.py`` without changing its frozen K=4
trajectory target, train/test/temporal partitions, nested tuning, metrics, or
serialization. It restricts the predictor schemas to either:

* ``baseline``: the UPenn parsimonious raw predictors; or
* ``use7_full``: those predictors plus seven day-1--7 CPAP fields.

Example commands (run once for each feature set)::

    conda run -n myenv2 python -m phase3_trajectory_analysis.train_parsimonious_trajectories \
      --assign results/trajectory/post-7-cpap-usage/gbtm_assign_mean_hrs_night_ho20_w01_15k_k4.csv \
      --tag gbtm_k4_post7_upenn_parsimonious_baseline_only --expected-k 4 \
      --feature-set baseline \
      --analysis-dir results/trajectory/post-7-cpap-usage/upenn-parsimonious \
      --device cpu --shap-importance

    conda run -n myenv2 python -m phase3_trajectory_analysis.train_parsimonious_trajectories \
      --assign results/trajectory/post-7-cpap-usage/gbtm_assign_mean_hrs_night_ho20_w01_15k_k4.csv \
      --tag gbtm_k4_post7_upenn_parsimonious_use7_full --expected-k 4 \
      --feature-set use7_full \
      --analysis-dir results/trajectory/post-7-cpap-usage/upenn-parsimonious \
      --device cpu --shap-importance
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import phase3_trajectory_analysis.train_trajectory_classifier as trajectory
from phase2_adherence_prediction.parsimonious_features import (
    SEVEN_DAY_CPAP_FEATURES,
    UPENN_PARSIMONIOUS_RAW_FEATURES,
)


def _ordered_union(*groups: tuple[str, ...]) -> list[str]:
    """Return unique column names while retaining the requested order."""
    return list(dict.fromkeys(column for group in groups for column in group))


def load_and_align_features(
    assignment: pd.DataFrame, feature_set: str
) -> tuple[pd.DataFrame, list[str], dict]:
    """Align and load only the requested baseline and optional CPAP columns."""
    if feature_set not in {"baseline", "use7_full"}:
        raise ValueError(
            "UPenn parsimonious trajectory models support only baseline or use7_full"
        )

    baseline_columns = list(UPENN_PARSIMONIOUS_RAW_FEATURES)
    feature_columns = baseline_columns.copy()
    if feature_set == "use7_full":
        feature_columns.extend(SEVEN_DAY_CPAP_FEATURES)

    source_15k = trajectory.V4 / "ins_15k"
    source_74k = trajectory.V4 / "ins_74k"
    if feature_set == "baseline":
        feature_files = {
            "main": source_15k / "X_15k_ins.parquet",
            "temp": source_15k / "X_15k_ins_temp.parquet",
        }
    else:
        feature_root = trajectory.EARLY_CPAP / "use7_full"
        feature_files = {
            "main": feature_root / "X_use7_full.parquet",
            "temp": feature_root / "X_use7_full_temp.parquet",
        }

    source_files = {
        "main": source_74k / "X_74k_ins.parquet",
        "temp": source_74k / "X_74k_ins_temp.parquet",
    }
    columns_to_read = _ordered_union(
        tuple(feature_columns), tuple(trajectory.ALIGN_COLUMNS)
    )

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


trajectory.load_and_align_features = load_and_align_features


if __name__ == "__main__":
    trajectory.main()
