"""Explain conditional class pairs in saved multiclass trajectory models.

For classes A and B, the conditional probability is P(B)/(P(A)+P(B)). Its
log odds equal the multiclass raw-margin contrast margin_B - margin_A. Native
XGBoost TreeSHAP contributions are additive on that margin scale, so the exact
pairwise contribution for each feature is SHAP_B - SHAP_A.

Only aggregate feature-importance tables and plots are saved. No patient-level
features, predictions, or SHAP values are written.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

import phase3_trajectory_analysis.evaluate_pairwise_trajectories as pairwise
import phase3_trajectory_analysis.train_trajectory_classifier as trajectory


VALIDATION_TOLERANCE = 1e-4
CLASS_NAMES = {
    1: "early collapse",
    2: "stable moderate",
    3: "gradual decline",
    4: "stable high",
}
MODEL_NAMES = {
    "baseline": "Baseline/setup-only",
    "use7_only": "First-week CPAP-only",
    "use7_full": "Full",
}
DIRECT_IDENTIFIER_COLUMNS = {
    "mrn",
    "ssn",
    "patient_name",
    "first_name",
    "last_name",
    "dob",
    "date_of_birth",
    "address",
}


def stable_sigmoid(values: np.ndarray) -> np.ndarray:
    """Numerically stable inverse logit."""
    values = np.asarray(values, dtype="float64")
    output = np.empty_like(values)
    nonnegative = values >= 0
    output[nonnegative] = 1 / (1 + np.exp(-values[nonnegative]))
    exponent = np.exp(values[~nonnegative])
    output[~nonnegative] = exponent / (1 + exponent)
    return output


def raw_feature_groups(
    raw_columns: list[str],
    encoded_columns: list[str],
    onehot_categories: dict[str, list],
) -> tuple[list[str], list[list[int]]]:
    """Map every encoded column back to its raw feature without ambiguity."""
    if len(raw_columns) != len(set(raw_columns)):
        raise ValueError("raw feature names must be unique")
    if len(encoded_columns) != len(set(encoded_columns)):
        raise ValueError("encoded feature names must be unique")
    expected_encoded: list[str] = []
    group_indices: list[list[int]] = []
    cursor = 0
    for raw_feature in raw_columns:
        if raw_feature == "HSAT/PSG":
            expanded = ["HSAT_PSG"]
        elif raw_feature in onehot_categories:
            expanded = [
                f"{raw_feature}_{category}"
                for category in onehot_categories[raw_feature]
            ]
        else:
            expanded = [raw_feature]
        if not expanded:
            raise ValueError(f"raw feature {raw_feature!r} has no encoded columns")
        expected_encoded.extend(expanded)
        group_indices.append(list(range(cursor, cursor + len(expanded))))
        cursor += len(expanded)
    if expected_encoded != encoded_columns:
        raise ValueError("raw-to-encoded feature grouping does not match model schema")
    return list(raw_columns), group_indices


def validate_native_shap(
    probability: np.ndarray,
    margins: np.ndarray,
    contributions: np.ndarray,
) -> dict[str, float]:
    """Verify native contributions and the conditional pair identity."""
    probability = trajectory.normalize_probability(probability)
    margins = np.asarray(margins, dtype="float64")
    contributions = np.asarray(contributions, dtype="float64")
    if margins.ndim != 2 or probability.shape != margins.shape:
        raise ValueError("probability and margin shapes differ")
    if contributions.shape[:2] != margins.shape:
        raise ValueError("SHAP contribution and margin shapes differ")
    if not np.isfinite(margins).all() or not np.isfinite(contributions).all():
        raise ValueError("non-finite margin or SHAP contribution")

    margin_error = float(np.max(np.abs(contributions.sum(axis=2) - margins)))
    shifted = margins - margins.max(axis=1, keepdims=True)
    softmax = np.exp(shifted)
    softmax /= softmax.sum(axis=1, keepdims=True)
    softmax_error = float(np.max(np.abs(probability - softmax)))
    pair_margin_error = 0.0
    pair_probability_error = 0.0
    for class_a, class_b in combinations(range(margins.shape[1]), 2):
        margin_difference = margins[:, class_b] - margins[:, class_a]
        contribution_difference = (
            contributions[:, class_b, :] - contributions[:, class_a, :]
        ).sum(axis=1)
        pair_margin_error = max(
            pair_margin_error,
            float(np.max(np.abs(contribution_difference - margin_difference))),
        )
        pair_probability_mass = probability[:, class_a] + probability[:, class_b]
        if (
            not np.isfinite(pair_probability_mass).all()
            or np.any(pair_probability_mass <= 0)
        ):
            raise ValueError("pair probability mass must be positive and finite")
        conditional_probability = probability[:, class_b] / pair_probability_mass
        if not np.isfinite(conditional_probability).all():
            raise ValueError("conditional pair probability must be finite")
        pair_probability_error = max(
            pair_probability_error,
            float(
                np.max(
                    np.abs(conditional_probability - stable_sigmoid(margin_difference))
                )
            ),
        )
    errors = {
        "max_margin_reconstruction_error": margin_error,
        "max_softmax_probability_error": softmax_error,
        "max_pair_margin_reconstruction_error": pair_margin_error,
        "max_conditional_probability_error": pair_probability_error,
    }
    if not np.isfinite(list(errors.values())).all():
        raise ValueError(f"native pairwise SHAP validation is non-finite: {errors}")
    if max(errors.values()) > VALIDATION_TOLERANCE:
        raise ValueError(f"native pairwise SHAP validation failed: {errors}")
    return errors


def grouped_contrast(
    encoded_contrast: np.ndarray, group_indices: list[list[int]]
) -> np.ndarray:
    """Sum encoded contributions per row before taking absolute group effects."""
    encoded_contrast = np.asarray(encoded_contrast, dtype="float64")
    if encoded_contrast.ndim != 2:
        raise ValueError("encoded SHAP contrast must be a two-dimensional matrix")
    flattened = [index for indices in group_indices for index in indices]
    valid_partition = (
        all(indices for indices in group_indices)
        and all(isinstance(index, (int, np.integer)) for index in flattened)
        and len(flattened) == len(set(flattened))
        and sorted(flattened) == list(range(encoded_contrast.shape[1]))
    )
    if not valid_partition:
        raise ValueError("feature groups must partition all encoded columns exactly once")
    grouped = np.column_stack(
        [encoded_contrast[:, indices].sum(axis=1) for indices in group_indices]
    )
    error = float(np.max(np.abs(grouped.sum(axis=1) - encoded_contrast.sum(axis=1))))
    if error > 1e-10:
        raise ValueError("raw feature grouping does not preserve SHAP additivity")
    return grouped


def summarize_contrast(
    eval_set: str,
    labels: np.ndarray,
    contrast: np.ndarray,
    feature_names: list[str],
    encoded_feature_counts: list[int],
    class_a: int,
    class_b: int,
) -> pd.DataFrame:
    """Aggregate a B-minus-A log-odds SHAP contrast over true A/B cases."""
    labels = np.asarray(labels)
    contrast = np.asarray(contrast, dtype="float64")
    if contrast.shape != (len(labels), len(feature_names)):
        raise ValueError("SHAP contrast and feature schema differ")
    keep = np.isin(labels, [class_a, class_b])
    values = contrast[keep]
    pair_labels = labels[keep]
    keep_a, keep_b = pair_labels == class_a, pair_labels == class_b
    if not keep_a.any() or not keep_b.any():
        raise ValueError("both pair classes must be represented")
    if not np.isfinite(values).all():
        raise ValueError("non-finite pairwise SHAP value")

    mean_abs = np.mean(np.abs(values), axis=0)
    total_mean_abs = float(mean_abs.sum())
    if not np.isfinite(total_mean_abs) or total_mean_abs <= 0:
        raise ValueError("pairwise SHAP importance has no positive finite mass")
    table = pd.DataFrame(
        {
            "eval_set": eval_set,
            "class_pair": f"{class_a}_vs_{class_b}",
            "class_a": class_a,
            "class_b": class_b,
            "positive_class": class_b,
            "n": len(values),
            "n_class_a": int(keep_a.sum()),
            "n_class_b": int(keep_b.sum()),
            "feature": feature_names,
            "encoded_feature_count": encoded_feature_counts,
            "mean_abs_shap_log_odds": mean_abs,
            "importance_share": mean_abs / total_mean_abs,
            "mean_shap_log_odds": np.mean(values, axis=0),
            "mean_abs_shap_true_class_a": np.mean(np.abs(values[keep_a]), axis=0),
            "mean_shap_true_class_a": np.mean(values[keep_a], axis=0),
            "mean_abs_shap_true_class_b": np.mean(np.abs(values[keep_b]), axis=0),
            "mean_shap_true_class_b": np.mean(values[keep_b], axis=0),
        }
    ).sort_values(
        ["mean_abs_shap_log_odds", "feature"],
        ascending=[False, True],
        kind="mergesort",
        ignore_index=True,
    )
    table.insert(8, "rank", np.arange(1, len(table) + 1))
    return table


def pairwise_shap_tables(
    contributions_by_set: dict[str, np.ndarray],
    labels_by_set: dict[str, np.ndarray],
    classes: np.ndarray,
    encoded_columns: list[str],
    raw_columns: list[str],
    group_indices: list[list[int]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create encoded and correctly grouped raw-feature importance tables."""
    evaluation_contributions = {
        **contributions_by_set,
        "test_plus_temporal": np.concatenate(
            [contributions_by_set["test"], contributions_by_set["temp"]], axis=0
        ),
    }
    evaluation_labels = {
        **labels_by_set,
        "test_plus_temporal": np.concatenate(
            [labels_by_set["test"], labels_by_set["temp"]]
        ),
    }
    encoded_tables, grouped_tables = [], []
    for eval_set in ("test", "temp", "test_plus_temporal"):
        contributions = evaluation_contributions[eval_set]
        labels = evaluation_labels[eval_set]
        for encoded_a, encoded_b in combinations(range(len(classes)), 2):
            class_a, class_b = int(classes[encoded_a]), int(classes[encoded_b])
            contrast = contributions[:, encoded_b, :] - contributions[:, encoded_a, :]
            encoded_tables.append(
                summarize_contrast(
                    eval_set,
                    labels,
                    contrast,
                    encoded_columns,
                    [1] * len(encoded_columns),
                    class_a,
                    class_b,
                )
            )
            grouped_tables.append(
                summarize_contrast(
                    eval_set,
                    labels,
                    grouped_contrast(contrast, group_indices),
                    raw_columns,
                    [len(indices) for indices in group_indices],
                    class_a,
                    class_b,
                )
            )
    return (
        pd.concat(encoded_tables, ignore_index=True),
        pd.concat(grouped_tables, ignore_index=True),
    )


def plot_pairwise_shap(
    importance: pd.DataFrame, path: Path, feature_set: str, top_n: int = 10
) -> None:
    """Plot the leading pooled raw-feature contrasts for all six class pairs."""
    import matplotlib.pyplot as plt

    pooled = importance.loc[importance["eval_set"].eq("test_plus_temporal")]
    present_classes = sorted(
        set(pooled["class_a"].unique()) | set(pooled["class_b"].unique())
    )
    pairs = list(combinations(present_classes, 2))
    if len(pairs) != 6:
        raise ValueError("plot requires all six pairs of four classes")
    fig, axes = plt.subplots(3, 2, figsize=(14, 14))
    for axis, (class_a, class_b) in zip(axes.flat, pairs, strict=True):
        top = pooled.loc[
            pooled["class_a"].eq(class_a) & pooled["class_b"].eq(class_b)
        ].nsmallest(top_n, "rank")
        axis.barh(
            top["feature"][::-1],
            top["mean_abs_shap_log_odds"][::-1],
            color="#3478a8",
        )
        axis.set_title(
            f"{class_a} vs {class_b}: {CLASS_NAMES[class_a]} / {CLASS_NAMES[class_b]}"
        )
        axis.set_xlabel("Mean absolute pairwise SHAP (log-odds)")
        axis.grid(axis="x", alpha=0.2)
        axis.tick_params(axis="y", labelsize=8)
        axis.set_xlim(left=0)
    fig.suptitle(
        f"Pairwise SHAP importance: {MODEL_NAMES[feature_set]}\n"
        "Test and temporal cohorts combined; class B minus class A",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def load_verified_context(params_path: Path) -> dict:
    """Load the frozen feature alignment and saved model with strict guards."""
    metadata = json.loads(params_path.read_text(encoding="utf-8"))
    if metadata["config"]["smoke"]:
        raise ValueError("pairwise SHAP requires a final non-smoke model")
    versions = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "xgboost": xgb.__version__,
    }
    if any(metadata["versions"][key] != value for key, value in versions.items()):
        raise ValueError("use the original Python/pandas/sklearn/XGBoost versions")
    normalized_columns = {
        str(column).strip().lower() for column in metadata["raw_feature_columns"]
    }
    if normalized_columns & DIRECT_IDENTIFIER_COLUMNS:
        raise ValueError("model schema unexpectedly contains a direct identifier")
    prefix = params_path.name.removesuffix("_params.json")
    model_path = params_path.parent / "models" / f"{prefix}.joblib"
    model_hash = trajectory.sha256_file(model_path)
    pairwise_provenance_path = params_path.parent / f"{prefix}_pairwise_provenance.json"
    pairwise_provenance = json.loads(
        pairwise_provenance_path.read_text(encoding="utf-8")
    )
    if (
        pairwise_provenance["source_params_sha256"]
        != trajectory.sha256_file(params_path)
        or pairwise_provenance["source_model_sha256"] != model_hash
    ):
        raise ValueError("saved model or parameters differ from pairwise evaluation")
    assignment_path = Path(metadata["assignment"]["path"])
    if trajectory.sha256_file(assignment_path) != metadata["assignment"]["sha256"]:
        raise ValueError("frozen assignment file changed")
    classes = np.array(sorted(map(int, metadata["class_mapping"])))
    assignment = trajectory.validate_assignment(
        pd.read_csv(assignment_path), len(classes)
    )
    for set_name, rows in assignment.groupby("set"):
        if (
            trajectory.hash_integer_set(rows["traj_id"])
            != metadata["assignment"]["set_hashes"][set_name]
        ):
            raise ValueError("frozen partition membership changed")
    feature_set = metadata["config"]["feature_set"]
    joined, raw_columns, fingerprints = trajectory.load_and_align_features(
        assignment, feature_set
    )
    if (
        raw_columns != metadata["raw_feature_columns"]
        or fingerprints != metadata["feature_files"]
    ):
        raise ValueError("feature inputs/schema differ from the original run")
    parts, categories = trajectory.encode_partitions(joined, raw_columns)
    bundle = joblib.load(model_path)
    if (
        bundle["feature_set"] != feature_set
        or bundle["original_classes"] != classes.tolist()
    ):
        raise ValueError("saved model feature set/class mapping mismatch")
    for key in ("raw_feature_columns", "encoded_feature_columns", "onehot_categories"):
        if bundle[key] != metadata[key]:
            raise ValueError(f"bundle/manifest mismatch: {key}")
    if categories != bundle["onehot_categories"]:
        raise ValueError("training-only categorical encoding changed")
    for set_name, (features, labels, _) in parts.items():
        if (
            list(features.columns) != bundle["encoded_feature_columns"]
            or len(labels) != metadata["counts"][set_name]
        ):
            raise ValueError("encoded schema or partition count changed")
    mapping = {int(key): value for key, value in metadata["class_mapping"].items()}
    if bundle["class_to_encoded"] != mapping or list(mapping.values()) != list(
        range(len(classes))
    ):
        raise ValueError("class probability ordering mismatch")
    return {
        "metadata": metadata,
        "versions": versions,
        "prefix": prefix,
        "model_path": model_path,
        "model_hash": model_hash,
        "pairwise_provenance_path": pairwise_provenance_path,
        "classes": classes,
        "parts": parts,
        "bundle": bundle,
        "raw_columns": raw_columns,
    }


def evaluate_pairwise_shap(params_path: Path) -> None:
    started = time.time()
    context = load_verified_context(params_path)
    metadata, parts, bundle = (
        context["metadata"],
        context["parts"],
        context["bundle"],
    )
    classes = context["classes"]
    encoded_columns = bundle["encoded_feature_columns"]
    raw_columns, group_indices = raw_feature_groups(
        context["raw_columns"], encoded_columns, bundle["onehot_categories"]
    )
    booster = bundle["model"].get_booster()
    booster.set_param({"device": "cpu"})
    if booster.feature_names != encoded_columns:
        raise ValueError("booster feature names differ from the encoded schema")
    if not np.array_equal(bundle["model"].classes_, np.arange(len(classes))):
        raise ValueError(
            "saved model class ordering differs from the probability schema"
        )
    reference = pd.read_csv(params_path.parent / f"{context['prefix']}_metrics.csv")
    mapping = {int(key): value for key, value in metadata["class_mapping"].items()}
    contributions_by_set, labels_by_set = {}, {}
    validation_by_set, metric_audit = {}, []
    for set_name in ("test", "temp"):
        features, labels, _ = parts[set_name]
        matrix = xgb.DMatrix(features)
        probability = booster.predict(matrix, strict_shape=True, validate_features=True)
        margins = booster.predict(
            matrix,
            output_margin=True,
            strict_shape=True,
            validate_features=True,
        )
        contributions = booster.predict(
            matrix,
            pred_contribs=True,
            strict_shape=True,
            approx_contribs=False,
            validate_features=True,
        )
        expected_shape = (len(features), len(classes), len(encoded_columns) + 1)
        if contributions.shape != expected_shape:
            raise ValueError(
                f"{set_name}: SHAP shape {contributions.shape}, expected {expected_shape}"
            )
        validation_by_set[set_name] = validate_native_shap(
            probability, margins, contributions
        )
        encoded_labels = np.array([mapping[int(label)] for label in labels])
        metric_audit.append(
            pairwise.verify_original_metrics(
                set_name,
                encoded_labels,
                trajectory.normalize_probability(probability),
                classes,
                reference,
            )
        )
        contributions_by_set[set_name] = contributions[:, :, :-1].astype("float64")
        labels_by_set[set_name] = labels
        print(
            f"{metadata['config']['feature_set']} / {set_name}: "
            "native SHAP identities and original metrics verified",
            flush=True,
        )

    encoded, grouped = pairwise_shap_tables(
        contributions_by_set,
        labels_by_set,
        classes,
        encoded_columns,
        raw_columns,
        group_indices,
    )
    feature_set = metadata["config"]["feature_set"]
    for table in (encoded, grouped):
        table.insert(0, "feature_set", feature_set)
    output_prefix = params_path.parent / f"{context['prefix']}_pairwise_shap"
    encoded_path = Path(f"{output_prefix}_importance.csv")
    grouped_path = Path(f"{output_prefix}_grouped_importance.csv")
    plot_path = (
        params_path.parent
        / "figures"
        / f"{context['prefix']}_pairwise_shap_importance.png"
    )
    encoded.to_csv(encoded_path, index=False)
    grouped.to_csv(grouped_path, index=False)
    plot_pairwise_shap(grouped, plot_path, feature_set)

    if trajectory.sha256_file(context["model_path"]) != context["model_hash"]:
        raise ValueError("source model unexpectedly changed")
    provenance = {
        "source_params": str(params_path.resolve()),
        "source_params_sha256": trajectory.sha256_file(params_path),
        "source_model_sha256": context["model_hash"],
        "source_pairwise_provenance": str(
            context["pairwise_provenance_path"].resolve()
        ),
        "source_pairwise_provenance_sha256": trajectory.sha256_file(
            context["pairwise_provenance_path"]
        ),
        "assignment": metadata["assignment"],
        "feature_set": feature_set,
        "classes": classes.tolist(),
        "counts": metadata["counts"],
        "raw_features": len(raw_columns),
        "encoded_features": len(encoded_columns),
        "evaluation_sets": ["test", "temp", "test_plus_temporal"],
        "method": (
            "native exact XGBoost TreeSHAP on raw multiclass margins; for pair "
            "A<B, feature contribution is SHAP_B-SHAP_A and positive values push "
            "conditional log odds toward class B"
        ),
        "conditional_identity": ("logit(P(B)/(P(A)+P(B))) = margin_B-margin_A"),
        "importance": (
            "mean absolute pairwise contribution among patients whose frozen true "
            "class is A or B"
        ),
        "raw_grouping": (
            "sum encoded contributions within each raw feature per patient before "
            "taking absolute values and cohort means"
        ),
        "tree_shap_approximate": False,
        "device_during_shap": "cpu",
        "validation_tolerance": VALIDATION_TOLERANCE,
        "validation_by_set": validation_by_set,
        "original_metric_audit": metric_audit,
        "patient_level_outputs_saved": False,
        "versions": {**context["versions"], "numpy": np.__version__},
        "evaluator_sha256": trajectory.sha256_file(Path(__file__)),
        "source_training_script_sha256": trajectory.sha256_file(
            Path(trajectory.__file__)
        ),
        "elapsed_minutes": (time.time() - started) / 60,
    }
    provenance_path = Path(f"{output_prefix}_provenance.json")
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(
        f"{feature_set}: pairwise SHAP saved; "
        f"{len(encoded):,} encoded and {len(grouped):,} grouped rows",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", required=True, type=Path)
    args = parser.parse_args()
    evaluate_pairwise_shap(args.params.resolve())


if __name__ == "__main__":
    main()
