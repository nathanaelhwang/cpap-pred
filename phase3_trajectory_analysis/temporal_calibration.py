"""Create aggregate-only Phase 3 temporal calibration artifacts.

No patient-level predictions, identifiers, or feature values are written.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm


REPO = Path(__file__).resolve().parents[1]

import phase3_trajectory_analysis.train_trajectory_classifier as trajectory  # noqa: E402


ANALYSIS = REPO / "results" / "trajectory" / "post-7-cpap-usage"
ASSIGNMENT = ANALYSIS / "gbtm_assign_mean_hrs_night_ho20_w01_15k_k4.csv"
OUTPUT_DIR = REPO / "results" / "calibration" / "phase3_trajectory_analysis"
EXPECTED_ASSIGNMENT_SHA256 = (
    "925f513d32e84cbbbb4cfd9d664ab06dde2666041cf4485ff68d3390b3781088"
)
LABELS = {
    1: "Early collapse",
    2: "Stable moderate",
    3: "Gradual decline",
    4: "Stable high",
}
MODEL_SPECS = (
    {
        "model": "Baseline only",
        "model_key": "baseline",
        "feature_set": "baseline",
        "bundle": ANALYSIS
        / "baseline-only"
        / "models"
        / "xgb_gbtm_k4_post7_baseline_only.joblib",
        "metadata": ANALYSIS
        / "baseline-only"
        / "xgb_gbtm_k4_post7_baseline_only_params.json",
    },
    {
        "model": "CPAP-data days 1-7 only",
        "model_key": "cpap_only",
        "feature_set": "use7_only",
        "bundle": ANALYSIS
        / "cpap-usage-only"
        / "models"
        / "xgb_gbtm_k4_post7_use7_only.joblib",
        "metadata": ANALYSIS
        / "cpap-usage-only"
        / "xgb_gbtm_k4_post7_use7_only_params.json",
    },
    {
        "model": "Baseline + CPAP-data days 1-7",
        "model_key": "baseline_plus_cpap",
        "feature_set": "use7_full",
        "bundle": ANALYSIS
        / "models"
        / "xgb_gbtm_k4_post7_use7_full.joblib",
        "metadata": ANALYSIS / "xgb_gbtm_k4_post7_use7_full_params.json",
    },
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def confidence_interval(result: object, index: int) -> tuple[float, float]:
    interval = np.asarray(result.conf_int(alpha=0.05), dtype="float64")
    return float(interval[index, 0]), float(interval[index, 1])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    assignment_hash = sha256_file(ASSIGNMENT)
    if assignment_hash != EXPECTED_ASSIGNMENT_SHA256:
        raise ValueError("Unexpected trajectory-assignment fingerprint")
    assignment = trajectory.validate_assignment(pd.read_csv(ASSIGNMENT), 4)

    metric_rows: list[dict[str, object]] = []
    decile_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for spec in MODEL_SPECS:
        metadata = json.loads(spec["metadata"].read_text(encoding="utf-8"))
        if metadata["assignment"]["sha256"] != assignment_hash:
            raise ValueError(f"Assignment mismatch for {spec['model']}")
        if metadata["config"]["feature_set"] != spec["feature_set"]:
            raise ValueError(f"Feature-set mismatch for {spec['model']}")

        bundle = joblib.load(spec["bundle"])
        if bundle["feature_set"] != spec["feature_set"]:
            raise ValueError(f"Bundle feature-set mismatch for {spec['model']}")
        joined, raw_columns, _ = trajectory.load_and_align_features(
            assignment, str(spec["feature_set"])
        )
        partitions, _ = trajectory.encode_partitions(joined, raw_columns)
        features, original_labels, _ = partitions["temp"]
        if list(features.columns) != bundle["encoded_feature_columns"]:
            raise ValueError(f"Encoded schema mismatch for {spec['model']}")

        probability = trajectory.normalize_probability(
            bundle["model"].predict_proba(features)
        )
        expected = np.eye(4, dtype="float64")[original_labels - 1]
        multiclass_brier = float(
            np.mean(np.sum((expected - probability) ** 2, axis=1))
        )
        briers: list[float] = []
        eces: list[float] = []
        joint_intercepts: list[float] = []
        slopes: list[float] = []

        for encoded_class, original_class in enumerate(range(1, 5)):
            outcome = (original_labels == original_class).astype("int8")
            predicted = probability[:, encoded_class]
            clipped = np.clip(predicted, 1e-15, 1 - 1e-15)
            logit = np.log(clipped / (1 - clipped))

            joint = sm.GLM(
                outcome,
                sm.add_constant(logit),
                family=sm.families.Binomial(),
            ).fit()
            intercept_low, intercept_high = confidence_interval(joint, 0)
            slope_low, slope_high = confidence_interval(joint, 1)
            calibration_intercept = float(joint.params[0])
            calibration_slope = float(joint.params[1])

            in_large = sm.GLM(
                outcome,
                np.ones((len(outcome), 1), dtype="float64"),
                family=sm.families.Binomial(),
                offset=logit,
            ).fit()
            in_large_low, in_large_high = confidence_interval(in_large, 0)

            # Exact equal-frequency deciles. Ranking with method="first" makes
            # bin sizes deterministic even if some predicted values tie.
            decile = (
                pd.qcut(
                    pd.Series(predicted).rank(method="first"),
                    q=10,
                    labels=False,
                )
                + 1
            )
            grouped = (
                pd.DataFrame(
                    {"decile": decile, "predicted": predicted, "outcome": outcome}
                )
                .groupby("decile", sort=True)
                .agg(
                    n=("outcome", "size"),
                    events=("outcome", "sum"),
                    mean_predicted=("predicted", "mean"),
                    min_predicted=("predicted", "min"),
                    max_predicted=("predicted", "max"),
                    observed_proportion=("outcome", "mean"),
                )
                .reset_index()
            )
            ece = float(
                np.sum(
                    grouped["n"]
                    / len(outcome)
                    * np.abs(
                        grouped["observed_proportion"] - grouped["mean_predicted"]
                    )
                )
            )
            brier = float(np.mean((outcome - predicted) ** 2))

            metric_rows.append(
                {
                    "model": spec["model"],
                    "model_key": spec["model_key"],
                    "class": original_class,
                    "trajectory": LABELS[original_class],
                    "n": len(outcome),
                    "events": int(outcome.sum()),
                    "prevalence": float(outcome.mean()),
                    "calibration_intercept_joint": calibration_intercept,
                    "calibration_intercept_joint_ci_low": intercept_low,
                    "calibration_intercept_joint_ci_high": intercept_high,
                    "calibration_slope": calibration_slope,
                    "calibration_slope_ci_low": slope_low,
                    "calibration_slope_ci_high": slope_high,
                    "calibration_in_large_slope_fixed_1": float(in_large.params[0]),
                    "calibration_in_large_ci_low": in_large_low,
                    "calibration_in_large_ci_high": in_large_high,
                    "brier_ovr": brier,
                    "ece10_equal_frequency": ece,
                }
            )
            for row in grouped.itertuples(index=False):
                decile_rows.append(
                    {
                        "model": spec["model"],
                        "model_key": spec["model_key"],
                        "class": original_class,
                        "trajectory": LABELS[original_class],
                        "decile": int(row.decile),
                        "n": int(row.n),
                        "events": int(row.events),
                        "mean_predicted": float(row.mean_predicted),
                        "min_predicted": float(row.min_predicted),
                        "max_predicted": float(row.max_predicted),
                        "observed_proportion": float(row.observed_proportion),
                    }
                )
            briers.append(brier)
            eces.append(ece)
            joint_intercepts.append(calibration_intercept)
            slopes.append(calibration_slope)

        summary_rows.append(
            {
                "model": spec["model"],
                "model_key": spec["model_key"],
                "n": len(original_labels),
                "multiclass_brier": multiclass_brier,
                "macro_ovr_brier": float(np.mean(briers)),
                "macro_ece10_equal_frequency": float(np.mean(eces)),
                "mean_joint_calibration_intercept": float(
                    np.mean(joint_intercepts)
                ),
                "mean_abs_joint_calibration_intercept": float(
                    np.mean(np.abs(joint_intercepts))
                ),
                "mean_calibration_slope": float(np.mean(slopes)),
                "assignment_sha256": assignment_hash,
                "model_bundle": str(spec["bundle"]),
            }
        )

    pd.DataFrame(metric_rows).to_csv(
        OUTPUT_DIR / "phase3_temporal_calibration_metrics.csv", index=False
    )
    pd.DataFrame(decile_rows).to_csv(
        OUTPUT_DIR / "phase3_temporal_calibration_deciles.csv", index=False
    )
    pd.DataFrame(summary_rows).to_csv(
        OUTPUT_DIR / "phase3_temporal_calibration_summary.csv", index=False
    )
    print(
        f"Wrote {len(metric_rows)} class metrics and {len(decile_rows)} decile rows; "
        "aggregate-only outputs."
    )


if __name__ == "__main__":
    main()
