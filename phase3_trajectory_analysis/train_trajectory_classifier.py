"""Predict a strict held-out K-class PAP trajectory in the 15k cohort.

The trajectory assignment must come from ``fit_latent_trajectories.R --holdout-frac 0.2``.
That file supplies the authoritative train/test/temporal split: the GBTM was
estimated on train only, while test and temporal labels were assigned from its
frozen class curves.  The classifier can use either prescription-time baseline
features alone, the prior ``use7_full`` block (baseline plus first-week PAP
telemetry), or ``use7_only``: only the seven telemetry features from the first
seven calendar nights anchored at first positive use.

The XGBoost procedure mirrors the prior v4 pipeline: 5x5 nested stratified CV,
40 Optuna trials in each outer fold, inner-fold early stopping, median optimal
parameters across the five outer folds, then one final refit on all training rows.
For this multiclass outcome, Optuna maximizes macro one-vs-rest ROC AUC and early
stopping monitors multiclass log loss.

Run in conda env ``myenv2``::

    python -m phase3_trajectory_analysis.train_trajectory_classifier \
      --assign results/trajectory/gbtm_assign_mean_hrs_night_ho20_b2_15k_k4.csv \
      --tag gbtm_k4_15k_strict
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

import phase2_adherence_prediction.xgboost_pipeline as ro


V4 = Path(__file__).resolve().parents[1] / Path("data/final_v4")
EARLY_CPAP = Path(__file__).resolve().parents[1] / Path("data/final_v4_earlycpap")
REPO = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO / "results" / "trajectory"
MODEL_DIR = REPO / "models" / "trajectory"

SEED = ro.SEED
N_OUTER = 5
N_INNER = 5
N_TRIALS = 40
N_ESTIMATORS_CEIL = 10_000
EARLY_STOPPING_ROUNDS = 50
N_BOOTSTRAP = 2_000
ALIGN_COLUMNS = ("age", "BMI", "AHI", "setup_latency")
TELEMETRY_FEATURES = (
    "mean_hrs_night",
    "pct_nights_used",
    "pct_nights_ge4h",
    "mean_usage_used",
    "mean_leak95_lpm",
    "mean_p95_cmh2o",
    "mean_rahi",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_integer_set(values: pd.Series) -> str:
    array = np.sort(values.to_numpy(dtype="<i8"))
    return hashlib.sha256(array.tobytes()).hexdigest()


def validate_assignment(assign: pd.DataFrame, expected_k: int) -> pd.DataFrame:
    required = {"traj_id", "split", "row_id", "class", "set"}
    missing = required - set(assign.columns)
    if missing:
        raise ValueError(f"assignment is missing required columns: {sorted(missing)}")
    if "mrn" in {column.lower() for column in assign.columns}:
        raise ValueError("assignment unexpectedly contains a direct patient identifier")

    assign = assign.copy()
    integer_columns = ["traj_id", "row_id", "class"]
    if "feature_row_id" in assign.columns:
        integer_columns.append("feature_row_id")
    for column in integer_columns:
        numeric = pd.to_numeric(assign[column], errors="raise")
        if numeric.isna().any() or not np.array_equal(numeric, np.floor(numeric)):
            raise ValueError(f"{column} must contain non-missing integers")
        assign[column] = numeric.astype("int64")
    if (assign["row_id"] < 0).any():
        raise ValueError("row_id must be nonnegative")
    if assign["traj_id"].duplicated().any():
        raise ValueError("assignment has duplicate traj_id values")
    if assign.duplicated(["split", "row_id"]).any():
        raise ValueError("assignment has duplicate (split, row_id) values")
    if "feature_row_id" in assign.columns:
        if (assign["feature_row_id"] < 0).any():
            raise ValueError("feature_row_id must be nonnegative")
        if assign.duplicated(["split", "feature_row_id"]).any():
            raise ValueError("assignment has duplicate (split, feature_row_id) values")

    expected_sets = {"train", "test", "temp"}
    if set(assign["set"]) != expected_sets:
        raise ValueError(f"set must be exactly {sorted(expected_sets)}")
    bad_main = assign[assign["set"].isin(["train", "test"])]["split"].ne("main")
    bad_temp = assign[assign["set"].eq("temp")]["split"].ne("temp")
    if bad_main.any() or bad_temp.any():
        raise ValueError("train/test must be main and temp must be temporal")

    expected_classes = set(range(1, expected_k + 1))
    for set_name in ("train", "test", "temp"):
        seen = set(assign.loc[assign["set"].eq(set_name), "class"])
        if seen != expected_classes:
            raise ValueError(
                f"{set_name} classes are {sorted(seen)}, expected {sorted(expected_classes)}"
            )
    if "max_post" in assign.columns:
        max_post = pd.to_numeric(assign["max_post"], errors="raise")
        if max_post.isna().any() or not max_post.between(0, 1).all():
            raise ValueError("max_post must be complete and lie in [0, 1]")
        assign["max_post"] = max_post.astype("float64")
    return assign


def load_and_align_features(
    assign: pd.DataFrame, feature_set: str
) -> tuple[pd.DataFrame, list[str], dict]:
    """Align 74k-indexed trajectory rows to the stored 15k feature order.

    The trajectory ``row_id`` is a split-local position in ``ins_74k``.  The 15k
    cohort is an order-preserving filter of that source, so sorting retained rows
    by the 74k position yields the 15k position.  We verify that mapping against
    four shared baseline columns before attaching the 157-column 15k feature block.
    """
    src_15k = V4 / "ins_15k"
    src_74k = V4 / "ins_74k"
    if feature_set == "baseline":
        feature_files = {
            "main": src_15k / "X_15k_ins.parquet",
            "temp": src_15k / "X_15k_ins_temp.parquet",
        }
    elif feature_set in {"use7_full", "use7_only"}:
        feature_root = EARLY_CPAP / "use7_full"
        feature_files = {
            "main": feature_root / "X_use7_full.parquet",
            "temp": feature_root / "X_use7_full_temp.parquet",
        }
    else:
        raise ValueError(f"unsupported feature set: {feature_set}")
    files = {
        "main": (
            feature_files["main"],
            src_74k / "X_74k_ins.parquet",
        ),
        "temp": (
            feature_files["temp"],
            src_74k / "X_74k_ins_temp.parquet",
        ),
    }

    frames: list[pd.DataFrame] = []
    fingerprints: dict[str, dict] = {}
    feature_columns: list[str] | None = None
    for split, (path_15k, path_74k) in files.items():
        features = pd.read_parquet(path_15k)
        source_check = pd.read_parquet(path_74k, columns=list(ALIGN_COLUMNS))
        split_rows = assign.loc[assign["split"].eq(split)]
        feature_index_column = (
            "feature_row_id" if "feature_row_id" in split_rows.columns else "row_id"
        )
        rows = split_rows.sort_values(feature_index_column).reset_index(drop=True)

        if feature_index_column == "row_id" and len(rows) != len(features):
            raise ValueError(
                f"{split}: legacy assignment has {len(rows):,} rows for "
                f"{len(features):,} 15k features and no feature_row_id"
            )
        if feature_index_column == "feature_row_id":
            feature_indices = rows[feature_index_column].to_numpy(dtype="int64")
            if len(feature_indices) and feature_indices.max() >= len(features):
                raise ValueError(f"{split}: feature_row_id exceeds the 15k feature table")
            features = features.iloc[feature_indices].reset_index(drop=True)
        else:
            features = features.reset_index(drop=True)
        if rows["row_id"].max() >= len(source_check):
            raise ValueError(f"{split}: a trajectory row_id exceeds the 74k feature table")

        retained_source = source_check.iloc[rows["row_id"].to_numpy()].reset_index(drop=True)
        for column in ALIGN_COLUMNS:
            left = retained_source[column].to_numpy(dtype="float64")
            right = features[column].to_numpy(dtype="float64")
            if not np.allclose(left, right, equal_nan=True):
                raise ValueError(f"{split}: order-preserving 15k alignment failed at {column}")

        features = features.drop(columns=[c for c in ro.DROP_COLS if c in features.columns])
        if feature_set == "baseline":
            unexpected_telemetry = (
                set(TELEMETRY_FEATURES) | {"p95_available"}
            ) & set(features.columns)
            if unexpected_telemetry:
                raise ValueError(
                    "baseline feature set unexpectedly contains first-week telemetry: "
                    f"{sorted(unexpected_telemetry)}"
                )
        if feature_set in {"use7_full", "use7_only"}:
            features = features.drop(columns="p95_available", errors="ignore")
            missing_telemetry = set(TELEMETRY_FEATURES) - set(features.columns)
            if missing_telemetry:
                raise ValueError(
                    f"{feature_set} is missing telemetry features: "
                    f"{sorted(missing_telemetry)}"
                )
        if feature_set == "use7_only":
            features = features.loc[:, list(TELEMETRY_FEATURES)].copy()
            if list(features.columns) != list(TELEMETRY_FEATURES):
                raise ValueError("use7_only must contain exactly the telemetry schema")
        if feature_columns is None:
            feature_columns = list(features.columns)
            if len(feature_columns) != len(set(feature_columns)):
                raise ValueError("duplicate raw feature names")
        elif list(features.columns) != feature_columns:
            raise ValueError("main and temporal raw feature schemas differ")

        rows = rows.copy()
        rows["feature_row_id"] = np.arange(len(rows), dtype="int64")
        frames.append(pd.concat([rows, features.reset_index(drop=True)], axis=1))
        fingerprints[split] = {
            "path": str(path_15k),
            "sha256": sha256_file(path_15k),
            "n_rows": len(features),
        }

    assert feature_columns is not None
    joined = pd.concat(frames, ignore_index=True)
    if len(joined) != len(assign):
        raise ValueError("feature join changed the assignment row count")
    return joined, feature_columns, fingerprints


def encode_partitions(
    joined: pd.DataFrame, feature_columns: list[str]
) -> tuple[dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]], dict[str, list]]:
    train_raw = joined.loc[joined["set"].eq("train"), feature_columns]
    # Strict preprocessing: categories are learned from classifier training only.
    onehot_categories = ro.build_onehot_categories(train_raw, train_raw.iloc[0:0])

    parts: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    encoded_columns: list[str] | None = None
    for set_name in ("train", "test", "temp"):
        rows = joined.loc[joined["set"].eq(set_name)]
        cleaned = ro.clean_numeric(rows[feature_columns], "15k", f"_{set_name}")
        encoded = ro.encode_features(cleaned, onehot_categories).astype("float32")
        if encoded_columns is None:
            encoded_columns = list(encoded.columns)
            if len(encoded_columns) != len(set(encoded_columns)):
                raise ValueError("duplicate encoded feature names")
        elif list(encoded.columns) != encoded_columns:
            raise ValueError(f"encoded feature schema differs in {set_name}")
        confidence = (
            rows["max_post"].to_numpy(dtype="float64")
            if "max_post" in rows.columns
            else np.full(len(rows), np.nan)
        )
        parts[set_name] = (
            encoded.reset_index(drop=True),
            rows["class"].to_numpy(dtype="int64"),
            confidence,
        )
    return parts, onehot_categories


def macro_ovr_auc(y: np.ndarray, probability: np.ndarray, n_classes: int) -> float:
    return float(
        roc_auc_score(
            y,
            probability,
            labels=np.arange(n_classes),
            multi_class="ovr",
            average="macro",
        )
    )


def normalize_probability(probability: np.ndarray) -> np.ndarray:
    """Remove harmless float32 row-sum drift before sklearn scoring."""
    probability = np.asarray(probability, dtype="float64")
    if (
        probability.ndim != 2
        or (probability < 0).any()
        or (probability > 1 + 1e-6).any()
    ):
        raise ValueError("model returned invalid class probabilities")
    row_sum = probability.sum(axis=1, keepdims=True)
    if not np.isfinite(probability).all() or (row_sum <= 0).any():
        raise ValueError("model returned invalid class probabilities")
    return probability / row_sum


def nested_cv(
    features: np.ndarray,
    labels: np.ndarray,
    n_classes: int,
    *,
    device: str,
    n_outer: int,
    n_inner: int,
    n_trials: int,
    n_estimators_ceiling: int,
    early_stopping_rounds: int,
) -> tuple[np.ndarray, list[float], list[dict]]:
    outer_cv = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=SEED)
    oof_probability = np.zeros((len(labels), n_classes), dtype="float64")
    outer_scores: list[float] = []
    best_params_per_fold: list[dict] = []

    for fold_index, (outer_train, outer_valid) in enumerate(
        outer_cv.split(features, labels), start=1
    ):
        x_train, x_valid = features[outer_train], features[outer_valid]
        y_train, y_valid = labels[outer_train], labels[outer_valid]
        inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=SEED)

        def objective(trial: optuna.Trial) -> float:
            trial_params = {
                "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "objective": "multi:softprob",
                "num_class": n_classes,
                "n_estimators": n_estimators_ceiling,
                "eval_metric": "mlogloss",
                "early_stopping_rounds": early_stopping_rounds,
                "tree_method": "hist",
                "device": device,
                "random_state": SEED,
                "n_jobs": -1,
                "verbosity": 0,
            }
            scores: list[float] = []
            best_iterations: list[int] = []
            for step, (inner_train, inner_valid) in enumerate(
                inner_cv.split(x_train, y_train), start=1
            ):
                model = xgb.XGBClassifier(**trial_params)
                model.fit(
                    x_train[inner_train],
                    y_train[inner_train],
                    eval_set=[(x_train[inner_valid], y_train[inner_valid])],
                    verbose=False,
                )
                probability = normalize_probability(
                    model.predict_proba(x_train[inner_valid])
                )
                scores.append(macro_ovr_auc(y_train[inner_valid], probability, n_classes))
                best_iterations.append(int(model.best_iteration) + 1)
                del model
                trial.report(float(np.mean(scores)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            trial.set_user_attr("mean_best_iter", int(np.mean(best_iterations)))
            return float(np.mean(scores))

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=10, n_warmup_steps=1
            ),
        )

        def report_trial(study_: optuna.Study, trial_: optuna.trial.FrozenTrial) -> None:
            if (trial_.number + 1) % 10 == 0 or trial_.number + 1 == n_trials:
                print(
                    f"outer {fold_index}/{n_outer}: trial {trial_.number + 1}/{n_trials}, "
                    f"best inner macro AUC={study_.best_value:.4f}",
                    flush=True,
                )

        study.optimize(
            objective,
            n_trials=n_trials,
            callbacks=[report_trial],
            show_progress_bar=False,
        )
        best_params = dict(study.best_params)
        best_n_estimators = int(study.best_trial.user_attrs["mean_best_iter"])
        outer_model = xgb.XGBClassifier(
            **best_params,
            objective="multi:softprob",
            num_class=n_classes,
            n_estimators=best_n_estimators,
            eval_metric="mlogloss",
            tree_method="hist",
            device=device,
            random_state=SEED,
            n_jobs=-1,
            verbosity=0,
        )
        outer_model.fit(x_train, y_train, verbose=False)
        oof_probability[outer_valid] = normalize_probability(
            outer_model.predict_proba(x_valid)
        )
        fold_score = macro_ovr_auc(y_valid, oof_probability[outer_valid], n_classes)
        outer_scores.append(fold_score)
        best_params_per_fold.append(
            {**best_params, "n_estimators": best_n_estimators}
        )
        n_pruned = sum(
            trial.state == optuna.trial.TrialState.PRUNED for trial in study.trials
        )
        print(
            f"outer {fold_index}/{n_outer} complete: macro AUC={fold_score:.4f}, "
            f"trees={best_n_estimators}, pruned={n_pruned}/{len(study.trials)}",
            flush=True,
        )
        del outer_model, study
        gc.collect()
    return oof_probability, outer_scores, best_params_per_fold


def metric_row(
    eval_set: str,
    labels: np.ndarray,
    probability: np.ndarray,
    original_classes: np.ndarray,
) -> dict:
    probability = normalize_probability(probability)
    n_classes = len(original_classes)
    predicted = probability.argmax(axis=1)
    binary = np.eye(n_classes, dtype="int8")[labels]
    precision, recall, per_f1, _ = precision_recall_fscore_support(
        labels,
        predicted,
        labels=np.arange(n_classes),
        zero_division=0,
    )
    row = {
        "eval_set": eval_set,
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "f1_macro": float(f1_score(labels, predicted, average="macro")),
        "log_loss": float(log_loss(labels, probability, labels=np.arange(n_classes))),
        "brier_multiclass": float(np.mean(np.sum((binary - probability) ** 2, axis=1))),
        "auc_ovr_macro": float(
            roc_auc_score(labels, probability, multi_class="ovr", average="macro")
        ),
        "auc_ovr_weighted": float(
            roc_auc_score(labels, probability, multi_class="ovr", average="weighted")
        ),
        "average_precision_macro": float(
            average_precision_score(binary, probability, average="macro")
        ),
        "average_precision_weighted": float(
            average_precision_score(binary, probability, average="weighted")
        ),
    }
    for encoded, original in enumerate(original_classes):
        suffix = f"class{int(original)}"
        row[f"n_{suffix}"] = int(binary[:, encoded].sum())
        row[f"prevalence_{suffix}"] = float(binary[:, encoded].mean())
        row[f"auc_ovr_{suffix}"] = float(
            roc_auc_score(binary[:, encoded], probability[:, encoded])
        )
        row[f"average_precision_{suffix}"] = float(
            average_precision_score(binary[:, encoded], probability[:, encoded])
        )
        row[f"precision_{suffix}"] = float(precision[encoded])
        row[f"recall_{suffix}"] = float(recall[encoded])
        row[f"f1_{suffix}"] = float(per_f1[encoded])
    return row


def add_auc_bootstrap_cis(
    row: dict,
    labels: np.ndarray,
    probability: np.ndarray,
    original_classes: np.ndarray,
    n_bootstrap: int,
) -> None:
    if n_bootstrap <= 0:
        return
    n_classes = len(original_classes)
    class_indices = [np.flatnonzero(labels == k) for k in range(n_classes)]
    class_weights = np.array([len(index) for index in class_indices], dtype="float64")
    class_weights /= class_weights.sum()
    rng = np.random.default_rng(SEED)
    boot_class_auc = np.empty((n_bootstrap, n_classes), dtype="float64")
    for bootstrap_index in range(n_bootstrap):
        sampled = np.concatenate(
            [rng.choice(index, size=len(index), replace=True) for index in class_indices]
        )
        for class_index in range(n_classes):
            boot_class_auc[bootstrap_index, class_index] = roc_auc_score(
                labels[sampled] == class_index,
                probability[sampled, class_index],
            )
    distributions = {
        "auc_ovr_macro": boot_class_auc.mean(axis=1),
        "auc_ovr_weighted": boot_class_auc @ class_weights,
    }
    for encoded, original in enumerate(original_classes):
        distributions[f"auc_ovr_class{int(original)}"] = boot_class_auc[:, encoded]
    for key, values in distributions.items():
        low, high = np.percentile(values, [2.5, 97.5])
        row[f"{key}_ci_low"] = float(low)
        row[f"{key}_ci_high"] = float(high)


def confusion_rows(
    eval_set: str,
    labels: np.ndarray,
    probability: np.ndarray,
    original_classes: np.ndarray,
) -> list[dict]:
    matrix = confusion_matrix(
        labels, probability.argmax(axis=1), labels=np.arange(len(original_classes))
    )
    output: list[dict] = []
    for true_index, true_class in enumerate(original_classes):
        denominator = matrix[true_index].sum()
        for predicted_index, predicted_class in enumerate(original_classes):
            count = int(matrix[true_index, predicted_index])
            output.append(
                {
                    "eval_set": eval_set,
                    "true_class": int(true_class),
                    "predicted_class": int(predicted_class),
                    "n": count,
                    "row_fraction": float(count / denominator),
                }
            )
    return output


def label_confidence_table(joined: pd.DataFrame) -> pd.DataFrame:
    if "max_post" not in joined.columns:
        return pd.DataFrame()
    return (
        joined.groupby(["set", "class"], observed=True)["max_post"]
        .agg(
            n="size",
            mean_assigned_posterior="mean",
            min_assigned_posterior="min",
            fraction_below_0_70=lambda values: float((values < 0.70).mean()),
        )
        .reset_index()
    )


def multiclass_shap_importance(
    model: xgb.XGBClassifier,
    features_by_set: dict[str, pd.DataFrame],
    feature_columns: list[str],
    original_classes: np.ndarray,
) -> pd.DataFrame:
    """Aggregate native XGBoost SHAP contributions without patient-level output."""
    booster = model.get_booster()
    evaluation_features = {
        **features_by_set,
        "test_plus_temporal": pd.concat(
            [features_by_set["test"], features_by_set["temp"]], ignore_index=True
        ),
    }
    rows: list[pd.DataFrame] = []
    for eval_set, features in evaluation_features.items():
        contributions = booster.predict(
            xgb.DMatrix(features), pred_contribs=True, strict_shape=True
        )
        expected_shape = (len(features), len(original_classes), len(feature_columns) + 1)
        if contributions.shape != expected_shape:
            raise ValueError(
                f"unexpected SHAP contribution shape {contributions.shape}; "
                f"expected {expected_shape}"
            )
        values = contributions[:, :, :-1]
        scopes: list[tuple[str, np.ndarray]] = [("overall", values)]
        scopes.extend(
            (f"class{int(original)}", values[:, encoded, :])
            for encoded, original in enumerate(original_classes)
        )
        for class_scope, scoped_values in scopes:
            axes = tuple(range(scoped_values.ndim - 1))
            table = pd.DataFrame(
                {
                    "eval_set": eval_set,
                    "class_scope": class_scope,
                    "feature": feature_columns,
                    "mean_abs_shap": np.mean(np.abs(scoped_values), axis=axes),
                    "mean_shap": np.mean(scoped_values, axis=axes),
                }
            ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
            table.insert(2, "rank", np.arange(1, len(table) + 1))
            rows.append(table)
    return pd.concat(rows, ignore_index=True)


def plot_shap_importance(importance: pd.DataFrame, path: Path, top_n: int = 20) -> None:
    import matplotlib.pyplot as plt

    top = importance.loc[
        importance["eval_set"].eq("test_plus_temporal")
        & importance["class_scope"].eq("overall")
    ].nsmallest(top_n, "rank")
    fig, axis = plt.subplots(figsize=(8.5, 6.5))
    axis.barh(top["feature"][::-1], top["mean_abs_shap"][::-1], color="#3478a8")
    axis.set_xlabel("Mean |SHAP value| across classes")
    axis.set_title("XGBoost feature importance: held-out + temporal cohorts")
    axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def telemetry_importance_table(
    gain_importance: pd.DataFrame, shap_importance: pd.DataFrame
) -> pd.DataFrame:
    gain = gain_importance.rename(columns={"rank": "gain_rank"})
    shap = shap_importance.loc[
        shap_importance["eval_set"].eq("test_plus_temporal")
        & shap_importance["class_scope"].eq("overall")
    ].rename(
        columns={
            "rank": "shap_rank",
            "mean_abs_shap": "mean_abs_shap_test_plus_temporal",
            "mean_shap": "mean_shap_test_plus_temporal",
        }
    )
    return (
        pd.DataFrame({"feature": TELEMETRY_FEATURES})
        .merge(gain[["feature", "gain_rank", "gain"]], on="feature", how="left")
        .merge(
            shap[
                [
                    "feature",
                    "shap_rank",
                    "mean_abs_shap_test_plus_temporal",
                    "mean_shap_test_plus_temporal",
                ]
            ],
            on="feature",
            how="left",
        )
        .sort_values("shap_rank", ignore_index=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assign", required=True, type=Path)
    parser.add_argument("--tag", default="gbtm_k4_15k_strict")
    parser.add_argument("--expected-k", type=int, default=4)
    parser.add_argument(
        "--feature-set",
        choices=("baseline", "use7_full", "use7_only"),
        default="baseline",
        help=(
            "baseline alone, baseline plus first-week PAP telemetry, or only the "
            "seven first-week PAP telemetry features"
        ),
    )
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        help="write aggregate results here, models under models/, and plots under figures/",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="override the model output directory independently of aggregate results",
    )
    parser.add_argument(
        "--shap-importance",
        action="store_true",
        help="export aggregate native multiclass SHAP importance for held-out cohorts",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default=ro.DEVICE)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="isolated 2x2/3-trial validation run; never overwrites final artifacts",
    )
    args = parser.parse_args()

    assignment_path = args.assign.resolve()
    n_outer = 2 if args.smoke else N_OUTER
    n_inner = 2 if args.smoke else N_INNER
    n_trials = 3 if args.smoke else N_TRIALS
    n_estimators_ceiling = 1_000 if args.smoke else N_ESTIMATORS_CEIL
    early_stopping_rounds = 20 if args.smoke else EARLY_STOPPING_ROUNDS
    n_bootstrap = 100 if args.smoke else N_BOOTSTRAP
    base_artifact_tag = args.tag
    if f"k{args.expected_k}" not in base_artifact_tag.lower():
        base_artifact_tag = f"{base_artifact_tag}_k{args.expected_k}"
    if args.feature_set != "baseline" and args.feature_set not in base_artifact_tag:
        base_artifact_tag = f"{base_artifact_tag}_{args.feature_set}"
    artifact_tag = f"SMOKE_{base_artifact_tag}" if args.smoke else base_artifact_tag
    artifact_prefix = f"xgb_{artifact_tag}"
    result_dir = args.analysis_dir.resolve() if args.analysis_dir else RESULT_DIR
    model_dir = (
        args.model_dir.resolve()
        if args.model_dir
        else result_dir / "models" if args.analysis_dir else MODEL_DIR
    )
    figure_dir = result_dir / "figures" if args.analysis_dir else REPO / "images" / "plots" / "trajectory"

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    assignment = validate_assignment(pd.read_csv(assignment_path), args.expected_k)
    counts = assignment.groupby(["set", "class"]).size().unstack(fill_value=0)
    print("strict label counts (aggregate only):")
    print(counts.to_string(), flush=True)

    joined, raw_feature_columns, feature_fingerprints = load_and_align_features(
        assignment, args.feature_set
    )
    if args.feature_set == "use7_only" and raw_feature_columns != list(
        TELEMETRY_FEATURES
    ):
        raise ValueError("use7_only leakage guard failed: non-telemetry feature present")
    if args.feature_set == "baseline":
        unexpected_telemetry = set(raw_feature_columns) & (
            set(TELEMETRY_FEATURES) | {"p95_available"}
        )
        if unexpected_telemetry:
            raise ValueError(
                "baseline leakage guard failed: first-week telemetry present: "
                f"{sorted(unexpected_telemetry)}"
            )
    parts, onehot_categories = encode_partitions(joined, raw_feature_columns)
    encoded_feature_columns = list(parts["train"][0].columns)
    print(
        f"aligned {len(joined):,} patients; {len(raw_feature_columns)} raw and "
        f"{len(encoded_feature_columns)} encoded {args.feature_set} features",
        flush=True,
    )

    original_classes = np.arange(1, args.expected_k + 1, dtype="int64")
    class_to_encoded = {int(value): index for index, value in enumerate(original_classes)}
    encoded_labels: dict[str, np.ndarray] = {}
    for set_name, (_, labels, _) in parts.items():
        encoded_labels[set_name] = np.array(
            [class_to_encoded[int(value)] for value in labels], dtype="int64"
        )

    train_features = parts["train"][0]
    train_labels = encoded_labels["train"]
    oof_probability, outer_scores, fold_params = nested_cv(
        train_features.to_numpy(),
        train_labels,
        len(original_classes),
        device=args.device,
        n_outer=n_outer,
        n_inner=n_inner,
        n_trials=n_trials,
        n_estimators_ceiling=n_estimators_ceiling,
        early_stopping_rounds=early_stopping_rounds,
    )
    final_params = ro.median_params(fold_params)
    print(f"median optimal parameters: {final_params}", flush=True)

    final_model = xgb.XGBClassifier(
        **final_params,
        objective="multi:softprob",
        num_class=len(original_classes),
        eval_metric="mlogloss",
        tree_method="hist",
        device=args.device,
        random_state=SEED,
        n_jobs=-1,
        verbosity=0,
    )
    final_model.fit(train_features, train_labels, verbose=False)

    probabilities = {"train_oof": normalize_probability(oof_probability)}
    for set_name in ("test", "temp"):
        probabilities[set_name] = normalize_probability(
            final_model.predict_proba(parts[set_name][0])
        )

    metric_rows: list[dict] = []
    confusion_output: list[dict] = []
    evaluation_labels = {
        "train_oof": train_labels,
        "test": encoded_labels["test"],
        "temp": encoded_labels["temp"],
    }
    for eval_set in ("train_oof", "test", "temp"):
        labels = evaluation_labels[eval_set]
        probability = probabilities[eval_set]
        row = metric_row(eval_set, labels, probability, original_classes)
        add_auc_bootstrap_cis(
            row, labels, probability, original_classes, n_bootstrap
        )
        metric_rows.append(row)
        confusion_output.extend(
            confusion_rows(eval_set, labels, probability, original_classes)
        )
        print(
            f"{eval_set}: n={row['n']:,}, macro AUC={row['auc_ovr_macro']:.4f} "
            f"[{row['auc_ovr_macro_ci_low']:.4f}, {row['auc_ovr_macro_ci_high']:.4f}], "
            f"balanced accuracy={row['balanced_accuracy']:.4f}, "
            f"macro F1={row['f1_macro']:.4f}",
            flush=True,
        )

    # Latent-label sensitivity: repeat test/temporal metrics for posterior >=0.70.
    if "max_post" in joined.columns:
        for set_name in ("test", "temp"):
            confidence = parts[set_name][2]
            keep = confidence >= 0.70
            labels = encoded_labels[set_name][keep]
            if keep.any() and len(np.unique(labels)) == len(original_classes):
                metric_rows.append(
                    metric_row(
                        f"{set_name}_posterior_ge_0.70",
                        labels,
                        probabilities[set_name][keep],
                        original_classes,
                    )
                )

    metrics_path = result_dir / f"{artifact_prefix}_metrics.csv"
    confusion_path = result_dir / f"{artifact_prefix}_confusion.csv"
    confidence_path = result_dir / f"{artifact_prefix}_label_confidence.csv"
    importance_path = result_dir / f"{artifact_prefix}_importance.csv"
    shap_importance_path = result_dir / f"{artifact_prefix}_shap_importance.csv"
    telemetry_importance_path = (
        result_dir / f"{artifact_prefix}_telemetry_importance.csv"
    )
    feature_block_path = result_dir / f"{artifact_prefix}_feature_block_importance.csv"
    shap_plot_path = figure_dir / f"{artifact_prefix}_shap_importance.png"
    params_path = result_dir / f"{artifact_prefix}_params.json"
    model_path = model_dir / f"{artifact_prefix}.joblib"

    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
    pd.DataFrame(confusion_output).to_csv(confusion_path, index=False)
    confidence = label_confidence_table(joined)
    if not confidence.empty:
        confidence.to_csv(confidence_path, index=False)
    importance = (
        pd.DataFrame(
            {
                "feature": encoded_feature_columns,
                "gain": final_model.feature_importances_,
            }
        )
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )
    importance.insert(0, "rank", np.arange(1, len(importance) + 1))
    importance.to_csv(importance_path, index=False)

    shap_importance = pd.DataFrame()
    if args.shap_importance:
        shap_importance = multiclass_shap_importance(
            final_model,
            {set_name: parts[set_name][0] for set_name in ("test", "temp")},
            encoded_feature_columns,
            original_classes,
        )
        shap_importance.to_csv(shap_importance_path, index=False)
        plot_shap_importance(shap_importance, shap_plot_path)
        if args.feature_set in {"use7_full", "use7_only"}:
            telemetry = telemetry_importance_table(importance, shap_importance)
            telemetry.to_csv(telemetry_importance_path, index=False)
            shap_global = shap_importance.loc[
                shap_importance["eval_set"].eq("test_plus_temporal")
                & shap_importance["class_scope"].eq("overall")
            ]
            blocks = (
                importance[["feature", "gain"]]
                .merge(shap_global[["feature", "mean_abs_shap"]], on="feature")
                .assign(
                    feature_block=lambda frame: np.where(
                        frame["feature"].isin(TELEMETRY_FEATURES),
                        "first_7_days_cpap",
                        "baseline",
                    )
                )
                .groupby("feature_block", as_index=False)
                .agg(
                    n_encoded_features=("feature", "size"),
                    total_gain=("gain", "sum"),
                    total_mean_abs_shap=("mean_abs_shap", "sum"),
                )
            )
            blocks["gain_share"] = blocks["total_gain"] / blocks["total_gain"].sum()
            blocks["mean_abs_shap_share"] = (
                blocks["total_mean_abs_shap"] / blocks["total_mean_abs_shap"].sum()
            )
            blocks.to_csv(feature_block_path, index=False)

    # Store a portable inference bundle, without patient-level predictions or IDs.
    final_model.set_params(device="cpu")
    joblib.dump(
        {
            "model": final_model,
            "original_classes": original_classes.tolist(),
            "class_to_encoded": class_to_encoded,
            "raw_feature_columns": raw_feature_columns,
            "encoded_feature_columns": encoded_feature_columns,
            "onehot_categories": onehot_categories,
            "feature_set": args.feature_set,
        },
        model_path,
    )

    metadata = {
        "design": (
            f"strict train-only K{args.expected_k} GBTM labels; "
            f"{args.feature_set} multiclass XGBoost"
        ),
        "assignment": {
            "path": str(assignment_path),
            "sha256": sha256_file(assignment_path),
            "set_hashes": {
                set_name: hash_integer_set(rows["traj_id"])
                for set_name, rows in assignment.groupby("set")
            },
        },
        "feature_files": feature_fingerprints,
        "counts": {
            set_name: int((assignment["set"] == set_name).sum())
            for set_name in ("train", "test", "temp")
        },
        "class_mapping": {
            str(original): encoded for original, encoded in class_to_encoded.items()
        },
        "config": {
            "seed": SEED,
            "outer_folds": n_outer,
            "inner_folds": n_inner,
            "trials_per_outer_fold": n_trials,
            "n_estimators_ceiling": n_estimators_ceiling,
            "early_stopping_rounds": early_stopping_rounds,
            "bootstrap_resamples": n_bootstrap,
            "device_during_training": args.device,
            "feature_set": args.feature_set,
            "shap_importance": args.shap_importance,
            "optuna_objective": "macro one-vs-rest ROC AUC",
            "early_stopping_metric": "multiclass log loss",
            "category_schema": "classifier training rows only",
            "smoke": args.smoke,
        },
        "search_space": {
            "learning_rate": "log[0.001, 0.3]",
            "max_depth": "int[3, 10]",
            "subsample": "[0.5, 1.0]",
            "colsample_bytree": "[0.5, 1.0]",
            "min_child_weight": "int[1, 10]",
        },
        "outer_macro_auc": outer_scores,
        "outer_macro_auc_mean": float(np.mean(outer_scores)),
        "outer_macro_auc_sd": float(np.std(outer_scores)),
        "outer_best_params": fold_params,
        "median_optimal_params": final_params,
        "raw_feature_columns": raw_feature_columns,
        "encoded_feature_columns": encoded_feature_columns,
        "onehot_categories": onehot_categories,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "optuna": optuna.__version__,
        },
        "elapsed_minutes": (time.time() - started) / 60,
    }
    params_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("top 15 gain importances:")
    print(importance.head(15).to_string(index=False), flush=True)
    if not shap_importance.empty:
        shap_top = shap_importance.loc[
            shap_importance["eval_set"].eq("test_plus_temporal")
            & shap_importance["class_scope"].eq("overall")
        ].head(15)
        print("top 15 held-out + temporal SHAP importances:")
        print(shap_top.to_string(index=False), flush=True)
    print(f"model: {model_path}", flush=True)
    print(f"aggregate results: {result_dir}", flush=True)


if __name__ == "__main__":
    main()
