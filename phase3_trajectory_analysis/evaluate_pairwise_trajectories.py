"""Evaluate all class pairs within a saved multiclass trajectory predictor.

The final model supplies test/temporal probabilities. Original outer-fold
settings reconstruct OOF probabilities without repeating hyperparameter search.
Only aggregate results are saved; source models and labels are never changed.
"""

from __future__ import annotations

import argparse
import gc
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
from sklearn.model_selection import StratifiedKFold

import phase3_trajectory_analysis.train_trajectory_classifier as trajectory


REPRODUCTION_TOLERANCE = 1e-7


def conditional_pair(
    labels: np.ndarray,
    probability: np.ndarray,
    classes: np.ndarray,
    class_a: int,
    class_b: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Restrict to true A/B cases and return P(B)/(P(A)+P(B))."""
    labels, classes = np.asarray(labels), np.asarray(classes)
    probability = np.asarray(probability, dtype="float64")
    if classes.ndim != 1 or len(np.unique(classes)) != len(classes):
        raise ValueError("classes must be a unique one-dimensional sequence")
    if labels.ndim != 1 or probability.shape != (len(labels), len(classes)):
        raise ValueError("label/probability/class dimensions do not match")
    if not np.isin(labels, classes).all():
        raise ValueError("labels include an unknown class")
    if class_a == class_b or not np.isin([class_a, class_b], classes).all():
        raise ValueError("pair must contain two different known classes")
    probability = trajectory.normalize_probability(probability)
    keep = np.isin(labels, [class_a, class_b])
    binary = (labels[keep] == class_b).astype("int8")
    if len(np.unique(binary)) != 2:
        raise ValueError("both pair classes must be present")
    index_a, index_b = [
        int(np.flatnonzero(classes == k)[0]) for k in (class_a, class_b)
    ]
    pair_mass = probability[keep, index_a] + probability[keep, index_b]
    if (pair_mass <= 0).any():
        raise ValueError("cannot condition on zero pair probability mass")
    return binary, probability[keep, index_b] / pair_mass, keep


def _weighted_binary_metrics(
    labels: np.ndarray, score: np.ndarray, weights: np.ndarray | None = None
) -> dict[str, float]:
    """Tie-aware weighted metrics; integer weights implement bootstrap repeats."""
    labels, score = np.asarray(labels), np.asarray(score, dtype="float64")
    weights = (
        np.ones(len(labels)) if weights is None else np.asarray(weights, dtype=float)
    )
    if labels.ndim != 1 or score.shape != labels.shape or weights.shape != labels.shape:
        raise ValueError("binary labels, scores and weights must be aligned vectors")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(score).all():
        raise ValueError("invalid binary labels or scores")
    if ((score < 0) | (score > 1)).any():
        raise ValueError("binary probability must lie in [0, 1]")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("weights must be finite and nonnegative")
    positive_weight = weights * labels
    negative_weight = weights * (1 - labels)
    n_b, n_a = positive_weight.sum(), negative_weight.sum()
    if min(n_a, n_b) <= 0:
        raise ValueError("both binary classes must have positive weight")

    # Sum bootstrap weights at each distinct score, preserving tied-score rules.
    _, group = np.unique(score, return_inverse=True)
    positives = np.bincount(group, weights=positive_weight)
    negatives = np.bincount(group, weights=negative_weight)
    auc = np.sum(positives * (np.cumsum(negatives) - 0.5 * negatives)) / (n_a * n_b)
    cum_b = np.cumsum(positives[::-1])
    cum_all = cum_b + np.cumsum(negatives[::-1])
    precision_at_score = np.divide(
        cum_b, cum_all, out=np.zeros_like(cum_b), where=cum_all > 0
    )
    average_precision = np.sum(positives[::-1] * precision_at_score) / n_b

    # A wins exact 0.5 ties, matching argmax over ordered [A, B] probabilities.
    predicted_b = score > 0.5
    true_b = np.sum(positive_weight[predicted_b])
    true_a = np.sum(negative_weight[~predicted_b])
    false_b, false_a = n_a - true_a, n_b - true_b
    precision_a = true_a / (true_a + false_a) if true_a + false_a else 0.0
    precision_b = true_b / (true_b + false_b) if true_b + false_b else 0.0
    f1_a = 2 * true_a / (2 * true_a + false_a + false_b)
    f1_b = 2 * true_b / (2 * true_b + false_a + false_b)
    clipped = np.clip(score, np.finfo(float).eps, 1 - np.finfo(float).eps)
    loss = -(labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped))
    return {
        "roc_auc": float(auc),
        "average_precision_class_b": float(average_precision),
        "accuracy": float((true_a + true_b) / (n_a + n_b)),
        "balanced_accuracy": float((true_a / n_a + true_b / n_b) / 2),
        "f1_macro": float((f1_a + f1_b) / 2),
        "log_loss": float(np.average(loss, weights=weights)),
        "brier_binary": float(np.average((score - labels) ** 2, weights=weights)),
        "precision_class_a": float(precision_a),
        "recall_class_a": float(true_a / n_a),
        "f1_class_a": float(f1_a),
        "precision_class_b": float(precision_b),
        "recall_class_b": float(true_b / n_b),
        "f1_class_b": float(f1_b),
    }


def pairwise_metrics(
    labels: np.ndarray,
    probability: np.ndarray,
    classes: np.ndarray,
    *,
    n_bootstrap: int = 2_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All unordered pairs, stratified percentile CIs, and binary confusion cells."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    classes = np.asarray(classes)
    metrics, confusion = [], []
    for class_a, class_b in combinations(classes.tolist(), 2):
        binary, score, keep = conditional_pair(
            labels, probability, classes, class_a, class_b
        )
        identity = {
            "class_pair": f"{class_a}_vs_{class_b}",
            "class_a": class_a,
            "class_b": class_b,
        }
        values = _weighted_binary_metrics(binary, score)
        indices = [np.flatnonzero(binary == k) for k in (0, 1)]
        rng = np.random.default_rng(seed)
        boot = np.empty((n_bootstrap, len(values)))
        for replicate in range(n_bootstrap):
            sample = np.concatenate(
                [rng.choice(index, len(index), replace=True) for index in indices]
            )
            weights = np.bincount(sample, minlength=len(binary))
            boot[replicate] = list(
                _weighted_binary_metrics(binary, score, weights).values()
            )
        lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
        full_prediction = classes[np.asarray(probability)[keep].argmax(axis=1)]
        row = {
            **identity,
            "positive_class": class_b,
            "n": len(binary),
            "n_class_a": len(indices[0]),
            "n_class_b": len(indices[1]),
            "prevalence_class_b": float(binary.mean()),
            "threshold": 0.5,
            "n_threshold_ties": int(np.sum(score == 0.5)),
            "full_model_outside_pair_fraction": float(
                (~np.isin(full_prediction, [class_a, class_b])).mean()
            ),
            **values,
        }
        for index, key in enumerate(values):
            row[f"{key}_ci_low"], row[f"{key}_ci_high"] = (
                float(lower[index]),
                float(upper[index]),
            )
        metrics.append(row)
        predicted = (score > 0.5).astype("int8")
        for true, predicted_class in ((0, 0), (0, 1), (1, 0), (1, 1)):
            count = int(np.sum((binary == true) & (predicted == predicted_class)))
            confusion.append(
                {
                    **identity,
                    "true_class": [class_a, class_b][true],
                    "predicted_class": [class_a, class_b][predicted_class],
                    "n": count,
                    "row_fraction": count / len(indices[true]),
                }
            )
    if not metrics:
        raise ValueError("at least two classes are required")
    return pd.DataFrame(metrics), pd.DataFrame(confusion)


def reconstruct_oof(
    features: np.ndarray, labels: np.ndarray, metadata: dict
) -> tuple[np.ndarray, list[dict]]:
    """Repeat only the original outer fits, never inner tuning or binary fitting."""
    config = metadata["config"]
    splitter = StratifiedKFold(
        config["outer_folds"], shuffle=True, random_state=config["seed"]
    )
    folds = metadata["outer_best_params"]
    if len(folds) != config["outer_folds"]:
        raise ValueError("recorded outer-fold settings are incomplete")
    n_classes = len(metadata["class_mapping"])
    probability = np.zeros((len(labels), n_classes))
    seen = np.zeros(len(labels), dtype="int8")
    audit = []
    for fold, (train, valid) in enumerate(splitter.split(features, labels)):
        model = xgb.XGBClassifier(
            **folds[fold],
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            tree_method="hist",
            device=config["device_during_training"],
            random_state=config["seed"],
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(features[train], labels[train], verbose=False)
        probability[valid] = trajectory.normalize_probability(
            model.predict_proba(features[valid])
        )
        seen[valid] += 1
        actual = trajectory.macro_ovr_auc(labels[valid], probability[valid], n_classes)
        expected = metadata["outer_macro_auc"][fold]
        if not np.isclose(actual, expected, atol=REPRODUCTION_TOLERANCE, rtol=0):
            raise ValueError(
                f"outer fold {fold + 1} did not reproduce its recorded AUC"
            )
        audit.append(
            {
                "outer_fold": fold + 1,
                "reference_auc": expected,
                "reconstructed_auc": actual,
            }
        )
        print(
            f"outer fold {fold + 1}/{len(folds)} reconstructed; AUC check passed",
            flush=True,
        )
        del model
        gc.collect()
    if not np.all(seen == 1):
        raise ValueError("OOF reconstruction did not predict every training row once")
    return trajectory.normalize_probability(probability), audit


def verify_original_metrics(
    eval_set: str,
    labels: np.ndarray,
    probability: np.ndarray,
    classes: np.ndarray,
    reference: pd.DataFrame,
) -> dict:
    actual = trajectory.metric_row(eval_set, labels, probability, classes)
    expected = reference.loc[reference["eval_set"].eq(eval_set)].iloc[0]
    for key, value in actual.items():
        if key != "eval_set" and (
            not np.isfinite(value) or not np.isfinite(float(expected[key]))
        ):
            raise ValueError(f"{eval_set}: non-finite reproduction metric {key}")
    differences = {
        key: abs(value - float(expected[key]))
        for key, value in actual.items()
        if key != "eval_set"
    }
    if max(differences.values()) > REPRODUCTION_TOLERANCE:
        failed = [
            key for key, value in differences.items() if value > REPRODUCTION_TOLERANCE
        ]
        raise ValueError(
            f"{eval_set}: original metric reproduction failed for {failed}"
        )
    return {
        "eval_set": eval_set,
        "n_metrics_checked": len(differences),
        "max_absolute_difference": max(differences.values()),
        "reference_macro_auc": float(expected["auc_ovr_macro"]),
        "recomputed_macro_auc": actual["auc_ovr_macro"],
    }


def evaluate_saved_model(params_path: Path, n_bootstrap: int) -> None:
    started = time.time()
    metadata = json.loads(params_path.read_text(encoding="utf-8"))
    if metadata["config"]["smoke"]:
        raise ValueError("pairwise final evaluation requires a non-smoke model")
    versions = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "xgboost": xgb.__version__,
    }
    if any(metadata["versions"][key] != value for key, value in versions.items()):
        raise ValueError("use the original Python/pandas/sklearn/XGBoost versions")
    prefix = params_path.name.removesuffix("_params.json")
    model_path = params_path.parent / "models" / f"{prefix}.joblib"
    model_hash = trajectory.sha256_file(model_path)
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
    encoded_labels = {
        key: np.array([mapping[int(label)] for label in part[1]])
        for key, part in parts.items()
    }
    reference = pd.read_csv(params_path.parent / f"{prefix}_metrics.csv")
    probabilities, metric_audit = {}, []
    for set_name in ("test", "temp"):
        probabilities[set_name] = trajectory.normalize_probability(
            bundle["model"].predict_proba(parts[set_name][0])
        )
        metric_audit.append(
            verify_original_metrics(
                set_name,
                encoded_labels[set_name],
                probabilities[set_name],
                classes,
                reference,
            )
        )
    print(f"{feature_set}: saved test/temporal model predictions verified", flush=True)
    probabilities["train_oof"], fold_audit = reconstruct_oof(
        parts["train"][0].to_numpy(), encoded_labels["train"], metadata
    )
    metric_audit.append(
        verify_original_metrics(
            "train_oof",
            encoded_labels["train"],
            probabilities["train_oof"],
            classes,
            reference,
        )
    )

    evaluations = {
        "train_oof": (parts["train"][1], probabilities["train_oof"]),
        "test": (parts["test"][1], probabilities["test"]),
        "temp": (parts["temp"][1], probabilities["temp"]),
    }
    for set_name in ("test", "temp"):
        keep = parts[set_name][2] >= 0.70
        name = f"{set_name}_posterior_ge_0.70"
        evaluations[name] = (parts[set_name][1][keep], probabilities[set_name][keep])
        metric_audit.append(
            verify_original_metrics(
                name,
                encoded_labels[set_name][keep],
                probabilities[set_name][keep],
                classes,
                reference,
            )
        )
    metric_tables, confusion_tables = [], []
    for eval_set, (labels, probability) in evaluations.items():
        metrics, confusion = pairwise_metrics(
            labels,
            probability,
            classes,
            n_bootstrap=n_bootstrap,
            seed=metadata["config"]["seed"],
        )
        for table in (metrics, confusion):
            table.insert(0, "eval_set", eval_set)
            table.insert(0, "feature_set", feature_set)
        metric_tables.append(metrics)
        confusion_tables.append(confusion)
        print(
            f"{feature_set} / {eval_set}: all six class-pair comparisons complete",
            flush=True,
        )

    if trajectory.sha256_file(model_path) != model_hash:
        raise ValueError("source model unexpectedly changed")
    output_prefix = params_path.parent / f"{prefix}_pairwise"
    pd.concat(metric_tables, ignore_index=True).to_csv(
        f"{output_prefix}_metrics.csv", index=False
    )
    pd.concat(confusion_tables, ignore_index=True).to_csv(
        f"{output_prefix}_confusion.csv", index=False
    )
    provenance = {
        "source_params": str(params_path.resolve()),
        "source_params_sha256": trajectory.sha256_file(params_path),
        "source_model_sha256": model_hash,
        "assignment": metadata["assignment"],
        "feature_set": feature_set,
        "counts": metadata["counts"],
        "raw_features": len(raw_columns),
        "encoded_features": len(bundle["encoded_feature_columns"]),
        "versions": versions,
        "bootstrap_resamples": n_bootstrap,
        "seed": metadata["config"]["seed"],
        "method": "true A/B cases only; score=P(B)/(P(A)+P(B)); B positive; score>0.5 predicts B; ties predict A",
        "confidence_intervals": "95% percentile bootstrap, independently resample patients within each true pair class; fixed predictions and class counts",
        "oof": "reconstructed original outer multiclass fits using recorded fold settings; no retuning; aggregate-validated",
        "reproduction_tolerance": REPRODUCTION_TOLERANCE,
        "fold_reproduction_audit": fold_audit,
        "metric_reproduction_audit": metric_audit,
        "patient_level_outputs_saved": False,
        "evaluator_sha256": trajectory.sha256_file(Path(__file__)),
        "source_training_script_sha256": trajectory.sha256_file(
            Path(trajectory.__file__)
        ),
        "elapsed_minutes": (time.time() - started) / 60,
    }
    Path(f"{output_prefix}_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    print(
        f"{feature_set}: aggregate pairwise results saved ({provenance['elapsed_minutes']:.1f} minutes)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--params", type=Path, required=True, help="existing final model's params.json"
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=2_000)
    args = parser.parse_args()
    evaluate_saved_model(args.params.resolve(), args.bootstrap_resamples)


if __name__ == "__main__":
    main()
