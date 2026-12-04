"""Create aggregate-only Phase 2 temporal calibration artifacts.

Only the binary outcome and predicted probability are read. No row-level
predictions, identifiers, or feature values are written.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


REPO = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO / "results" / "calibration" / "phase2_adherence_prediction"
MODEL_SPECS = (
    (
        "Baseline only",
        "baseline",
        REPO
        / "results"
        / "tree-based"
        / "predicted_proba"
        / "v4_model_15k_1yr_4h_temporal_proba.csv",
    ),
    (
        "CPAP-data days 1–7 only",
        "cpap_only",
        REPO
        / "results"
        / "tree-based"
        / "cpap_data"
        / "main-analysis"
        / "predicted_proba"
        / "ec_use7_1yr_4h_temporal_proba.csv",
    ),
    (
        "Baseline + CPAP-data days 1–7",
        "baseline_plus_cpap",
        REPO
        / "results"
        / "tree-based"
        / "cpap_data"
        / "main-analysis"
        / "predicted_proba"
        / "ec_use7_full_1yr_4h_temporal_proba.csv",
    ),
)


def confidence_interval(result: object, index: int) -> tuple[float, float]:
    interval = np.asarray(result.conf_int(alpha=0.05), dtype="float64")
    return float(interval[index, 0]), float(interval[index, 1])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, object]] = []
    decile_rows: list[dict[str, object]] = []
    reference_outcome: np.ndarray | None = None

    for model, model_key, source in MODEL_SPECS:
        data = pd.read_csv(source, usecols=["y_true", "y_pred_proba"])
        outcome = data["y_true"].to_numpy(dtype="int8")
        predicted = data["y_pred_proba"].to_numpy(dtype="float64")
        if reference_outcome is None:
            reference_outcome = outcome.copy()
        elif not np.array_equal(reference_outcome, outcome):
            raise ValueError("Temporal outcomes differ across Phase 2 model files")
        if len(outcome) != 1676 or np.any(~np.isfinite(predicted)):
            raise ValueError(f"Unexpected temporal prediction data for {model}")

        clipped = np.clip(predicted, 1e-15, 1 - 1e-15)
        logit = np.log(clipped / (1 - clipped))
        joint = sm.GLM(
            outcome,
            sm.add_constant(logit),
            family=sm.families.Binomial(),
        ).fit()
        intercept_low, intercept_high = confidence_interval(joint, 0)
        slope_low, slope_high = confidence_interval(joint, 1)
        in_large = sm.GLM(
            outcome,
            np.ones((len(outcome), 1), dtype="float64"),
            family=sm.families.Binomial(),
            offset=logit,
        ).fit()
        in_large_low, in_large_high = confidence_interval(in_large, 0)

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
                * np.abs(grouped["observed_proportion"] - grouped["mean_predicted"])
            )
        )
        metric_rows.append(
            {
                "model": model,
                "model_key": model_key,
                "n": len(outcome),
                "events": int(outcome.sum()),
                "prevalence": float(outcome.mean()),
                "mean_predicted": float(predicted.mean()),
                "calibration_intercept_joint": float(joint.params[0]),
                "calibration_intercept_joint_ci_low": intercept_low,
                "calibration_intercept_joint_ci_high": intercept_high,
                "calibration_slope": float(joint.params[1]),
                "calibration_slope_ci_low": slope_low,
                "calibration_slope_ci_high": slope_high,
                "calibration_in_large_slope_fixed_1": float(in_large.params[0]),
                "calibration_in_large_ci_low": in_large_low,
                "calibration_in_large_ci_high": in_large_high,
                "brier": float(np.mean((outcome - predicted) ** 2)),
                "ece10_equal_frequency": ece,
                "source": str(source),
            }
        )
        for row in grouped.itertuples(index=False):
            decile_rows.append(
                {
                    "model": model,
                    "model_key": model_key,
                    "decile": int(row.decile),
                    "n": int(row.n),
                    "events": int(row.events),
                    "mean_predicted": float(row.mean_predicted),
                    "min_predicted": float(row.min_predicted),
                    "max_predicted": float(row.max_predicted),
                    "observed_proportion": float(row.observed_proportion),
                }
            )

    pd.DataFrame(metric_rows).to_csv(
        OUTPUT_DIR / "phase2_temporal_calibration_metrics.csv", index=False
    )
    pd.DataFrame(decile_rows).to_csv(
        OUTPUT_DIR / "phase2_temporal_calibration_deciles.csv", index=False
    )
    print(
        f"Wrote {len(metric_rows)} model metrics and {len(decile_rows)} decile rows; "
        "aggregate-only outputs."
    )


if __name__ == "__main__":
    main()
